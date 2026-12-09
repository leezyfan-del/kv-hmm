"""Check every measured request and normalize elapsed time to GPU-only SGLang."""
import argparse
from collections import defaultdict
import csv
from itertools import combinations
import json
import statistics

from replay import HERE, load
from pathlib import Path

def report(runs):
    manifest,group=load()
    reference={r['rid']:r for rows in group.values() for r in rows}
    entries={}
    comparisons={}
    groups=defaultdict(list)
    trace={}
    settings=None
    hierarchical=None
    shared=('model_path','context_length','dtype','kv_cache_dtype','max_total_tokens','max_running_requests',
            'tp_size','pp_size','dp_size','page_size','random_seed','disable_cuda_graph','attention_backend')
    for p in sorted(runs.glob('*/summary.json')):
        d=p.parent
        summary=json.loads(p.read_text())
        assert summary['trace_sha256']==manifest['measured_16_sha256']
        cfg=json.loads((d/'server-config.json').read_text())
        same={k:cfg[k] for k in shared}
        same['physical_device']=json.loads((d/'spec.json').read_text())['device']
        if settings is None: settings=same
        assert same==settings
        if summary['arm']!='gpu':
            physical={k:cfg[k] for k in ('hicache_size','hicache_ratio','hicache_mem_layout','hicache_io_backend','hicache_write_policy')}
            if hierarchical is None: hierarchical=physical
            assert hierarchical==physical
        rows=[json.loads(l) for l in (d/'requests.jsonl').read_text().splitlines()]
        by_id={r['rid']:r for r in rows}
        assert len(rows)==len(reference) and by_id.keys()==reference.keys()
        for key,a in by_id.items():
            assert all(a[k]==reference[key][k] for k in ('workflow_id','stage','agent','finqa_line','prompt_sha256'))
        exact_context=0
        all_natural_lanes=0
        for source in group.values():
            equal_so_far=True
            for r in source:
                exact_context+=int(equal_so_far)
                observed=by_id[r['rid']]
                equal_so_far=equal_so_far and observed['output_ids']==r['output_ids'] and observed['finish_reason']==r['finish_reason']
            all_natural_lanes+=int(equal_so_far)
        summary['requests_whose_prior_lane_outputs_equal_archive']=exact_context
        summary['complete_lanes_matching_archived_tokens_and_stops']=all_natural_lanes
        after=d/'internal-after.json'
        if summary['arm']=='hmm' and after.is_file():
            summary['hmm_policy_counters_by_rank']=[rank.get('hmm_cache_stats') for rank in json.loads(after.read_text())]
        entries[d.name]=summary
        groups[summary['arm']].append(summary)
        trace[d.name]=by_id
    if not entries:
        raise SystemExit('No completed GPU serving runs found')
    trace['archived-natural']=reference
    for a,b in combinations(trace,2):
        mismatches=[]
        for rid,x in trace[a].items():
            y=trace[b][rid]
            if x['output_ids']!=y['output_ids'] or x['finish_reason']!=y['finish_reason']:
                idx=next((i for i,(u,v) in enumerate(zip(x['output_ids'],y['output_ids'])) if u!=v),
                         min(len(x['output_ids']),len(y['output_ids'])))
                mismatches.append(dict(rid=rid,first_difference_or_common_prefix_length=idx,
                                      lengths=[len(x['output_ids']),len(y['output_ids'])],
                                      finish_reasons=[x['finish_reason'],y['finish_reason']]))
        comparisons[a+'/'+b]=dict(exact_sequences_and_stops=64-len(mismatches),total=64,differences=mismatches)
    aggregate={k:dict(series=len(values),mean_makespan_s=statistics.mean(x['group_makespan_s'] for x in values),
                  mean_instance_s=statistics.mean(x['mean_workflow_completion_s'] for x in values),
                  min_peak_inflight=min(x['peak_client_inflight'] for x in values)) for k,values in groups.items()}
    for arm,item in aggregate.items():
        for b in ('gpu','kvflow'):
            if b in aggregate:
                item[f'makespan_speedup_over_{b}']=aggregate[b]['mean_makespan_s']/item['mean_makespan_s']
                item[f'mean_instance_speedup_over_{b}']=aggregate[b]['mean_instance_s']/item['mean_instance_s']
                item[f'all_outputs_equal_{b}']=all(
                    all(trace[x][rid]['output_ids']==trace[y][rid]['output_ids'] and
                        trace[x][rid]['finish_reason']==trace[y][rid]['finish_reason'] for rid in reference)
                    for x in entries if entries[x]['arm']==arm for y in entries if entries[y]['arm']==b)
    return dict(physical_configuration=settings,hierarchical_configuration=hierarchical,trace_sha256=manifest['measured_16_sha256'],arms=aggregate,
                measured_series=entries,token_and_stop_checks=comparisons)

def write_tables(out, data):
    with (out.parent/'workflow-latency.csv').open('w') as stream:
        writer=csv.writer(stream)
        writer.writerow(['trial','arm','workflow_id','FinQA line','group release to reply (s)','lane release to reply (s)'])
        for name,run in data['measured_series'].items():
            for lane in run['workflow_latencies']:
                writer.writerow([name,run['arm'],lane['workflow_id'],lane['finqa_line'],
                                 lane['completion_from_group_start_s'],lane['end_to_end_from_lane_release_s']])
    lines=['# 图 7 补充回放结果', '',
           'Llama-3.1-8B、RTX 4090，16 个真实问题、每题四个角色。组完成时间从统一放行及初始图更新之前到最后一条响应。'
           '平均实例延迟按每题从统一起点到最后一条响应计算。', '',
           '| 系统 | 全组完成（秒） | 平均实例（秒） | 全组相对 GPU-only 倍率 | 平均实例相对 GPU-only 倍率 |'
           ' 峰值客户端在途 | 实际输出 token | 与归档全等的请求 |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    labels={'gpu':'GPU-only SGLang','hicache':'HiCache','kvflow':'KVFlow graph','hmm':'HMM'}
    for arm,stats in data['arms'].items():
        exact=[x['outputs_equal_archived'] for x in data['measured_series'].values() if x['arm']==arm]
        tokens=[x['sum_generated_tokens'] for x in data['measured_series'].values() if x['arm']==arm]
        speed=lambda key: '—' if key not in stats else f"{stats[key]:.3f}×"
        lines.append(f"| {labels[arm]} | {stats['mean_makespan_s']:.3f} | {stats['mean_instance_s']:.3f} | "
           f"{speed('makespan_speedup_over_gpu')} | {speed('mean_instance_speedup_over_gpu')} | "
           f"{stats['min_peak_inflight']} | {', '.join(map(str,tokens))} | {', '.join(str(x)+'/64' for x in exact)} |")
    lines.extend(['','每个工作流在收到上一条响应后才发下一条；下游输入固定为原始自然生成轨迹中的提示。'
                  '输出内容和停止原因任一不一致均计为差异。',''])
    for pair,item in data['token_and_stop_checks'].items():
        lines.append(f"- {pair} 的完整输出与停止原因相同 {item['exact_sequences_and_stops']}/64。")
    lines.extend(['','[逐题延迟](workflow-latency.csv) · [逐请求核对和配置](report.json) · [数据来源和协议](README.md)',''])
    out.with_suffix('.md').write_text('\n'.join(lines))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=HERE/'runs-8b')
    p.add_argument('--out',type=Path,default=HERE/'report.json')
    a=p.parse_args()
    result=report(a.runs)
    a.out.write_text(json.dumps(result,indent=2)+'\n')
    write_tables(a.out,result)
    print(json.dumps(result['arms'],indent=2))
