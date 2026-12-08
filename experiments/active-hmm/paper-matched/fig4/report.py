"""Aggregate original-byte Fig. 4 replay series and validate per-request equality."""
import argparse
import csv
from itertools import combinations
import json
from pathlib import Path
import statistics
from run import load_profile

here = Path(__file__).resolve().parent

def compare_trial(left, right):
    different = []
    matched = total = 0
    for a,b in zip(left,right,strict=True):
        assert all(a[k]==b[k] for k in ('round','stage','rid','agent','prompt_sha256','prompt_tokens','finish_reason'))
        delta=[i for i,(x,y) in enumerate(zip(a['output_ids'],b['output_ids'],strict=True)) if x!=y]
        total+=len(a['output_ids'])
        matched+=len(a['output_ids'])-len(delta)
        if delta:
            different.append(dict(rid=a['rid'],first_divergent_zero_based=delta[0],
                                  differing_positions=len(delta),cached=[a['cached_tokens'],b['cached_tokens']]))
    return dict(equal_requests=len(left)-len(different),total_requests=len(left),
                matching_token_positions=matched,output_token_positions=total,differences=different)

def aggregate(runs, out):
    results={}
    round_metrics=[]
    for setting in sorted(runs.glob('fig4-*')):
        trials={}; groups={}; series={}; common=None
        profile,_,_,trajectory,_=load_profile(setting.name)
        for folder in sorted(setting.iterdir()):
            if not (folder/'summary.json').is_file():
                continue
            with (folder/'requests.jsonl').open() as stream:
                rows=[json.loads(l) for l in stream]
            spec=json.loads((folder/'spec.json').read_text())
            config=json.loads((folder/'server-config.json').read_text())
            keys=('model_path','context_length','dtype','kv_cache_dtype','max_total_tokens',
                  'max_running_requests','random_seed','chunked_prefill_size','gpu_id_step',
                  'attention_backend','decode_attention_backend','pp_size','tp_size','dp_size',
                  'page_size','mem_fraction_static','disable_cuda_graph')
            shared={k:config[k] for k in keys}
            shared.update({k:spec[k] for k in ('gpu','source_gzip_sha256','source_jsonl_sha256','prepared_prompt_series_sha256',
                           'context','gpu_slots','host_gib','rounds','warmup_per_agent','temperature','model')})
            if common is None: common=shared
            assert shared==common, setting.name
            summary=json.loads((folder/'summary.json').read_text())
            n=summary['rounds']
            assert 1<=n<=10 and len(rows)==n*profile['stages']
            flattened=[entry for group in trajectory[:n] for entry in group]
            for row,(role,ids,digest) in zip(rows,flattened,strict=True):
                assert role==row['agent'] and len(ids)==row['prompt_tokens'] and digest==row['prompt_sha256']
                assert len(row['output_ids'])==profile['new_tokens']
            policy = summary['arm'].removesuffix('-evict')
            if policy=='hmm':
                states=json.loads((folder/'internal-after.json').read_text())
                summary['hmm_policy_counters_by_rank']=[s.get('hmm_cache_stats') for s in states]
                if summary['arm']=='hmm-evict':
                    assert all(s and s.get('prefetches',0)==0 for s in summary['hmm_policy_counters_by_rank'])
            summary['client_graph_update_s']=sum(r['graph_s'] for r in rows) if policy=='kvflow' else 0
            summary['client_generate_s']=sum(r['generate_s'] for r in rows)
            name=folder.name
            groups.setdefault(summary['arm'],[]).append(name)
            trials[name]=rows; series[name]=summary
            for num,latency in enumerate(summary['round_latency_s'],1):
                round_metrics.append((setting.name,name,summary['arm'],num,latency))
        if not trials:
            continue
        pairs={f'{x} / {y}':compare_trial(trials[x],trials[y]) for x,y in combinations(trials,2)}
        arms={}
        for arm,keys in groups.items():
            trialsums=[series[k]['ten_round_series_s'] for k in keys]
            arms[arm]=dict(independent_series=len(keys),mean_series_s=statistics.mean(trialsums),
                           series_sd_s=statistics.stdev(trialsums) if len(trialsums)>1 else None,
                           mean_round_s=statistics.mean(series[k]['mean_round_s'] for k in keys),
                           mean_first_round_s=statistics.mean(series[k]['first_round_s'] for k in keys),
                           mean_hot_round_s=(statistics.mean(series[k]['warm_round_mean_s'] for k in keys)
                                            if series[keys[0]]['rounds']>1 else None),
                           mean_graph_update_series_s=statistics.mean(series[k]['client_graph_update_s'] for k in keys),
                           mean_generate_series_s=statistics.mean(series[k]['client_generate_s'] for k in keys),
                           cached_tokens_per_series=statistics.mean(series[k]['cached_tokens'] for k in keys))
        for arm,s in arms.items():
            for reference in ('gpu','kvflow'):
                if reference not in arms: continue
                s[f'speedup_over_{reference}']=arms[reference]['mean_series_s']/s['mean_series_s']
                equal=all(a['output_ids']==b['output_ids'] for ref in groups[reference] for key in groups[arm]
                          for a,b in zip(trials[ref],trials[key],strict=True))
                s[f'all_outputs_equal_{reference}']=equal
        results[setting.name]=dict(effective_settings=common,arms=arms,output_comparisons=pairs,series=series)
    out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(results,indent=2)+'\n')
    with (out/'round-latency.csv').open('w') as handle:
        writer=csv.writer(handle)
        writer.writerow(('profile','series','arm','round','workflow_latency_seconds'))
        writer.writerows(round_metrics)
    page=['# 单工作流每轮端到端延迟', '',
          '每轮包含十次串行生成。KVFlow 图更新计入该轮时间。首轮计时从固定前缀预热结束后开始。'
          '同一配置有多个独立运行时，表中的各轮数值为多次运行的该轮均值。', '']
    labels={'gpu':'GPU-only SGLang','hicache':'HiCache','kvflow-evict':'KVFlow 关闭预取',
            'kvflow':'KVFlow graph','hmm-evict':'HMM 关闭预取','hmm':'HMM'}
    for profile,result in results.items():
        arms=[k for k in labels if k in result['arms']]
        metrics=result['arms']
        trials_by_arm={arm:[v for v in result['series'].values() if v['arm']==arm] for arm in arms}
        n=next(iter(result['series'].values()))['rounds']
        page.extend([f'## {profile}', '', '| 指标 | '+' | '.join(labels[k] for k in arms)+' |',
                     '|---|'+'---:|'*len(arms)])
        for ri in range(n):
            mean=[statistics.mean(s['round_latency_s'][ri] for s in trials_by_arm[k]) for k in arms]
            page.append(f'| 第 {ri+1} 轮（秒） | '+' | '.join(f'{v:.3f}' for v in mean)+' |')
        rows=[('全部轮次合计（秒）','mean_series_s'),('独立十轮系列间的样本标准差（秒）','series_sd_s'),
              ('热轮均值（秒）','mean_hot_round_s'),('客户端更新图的总用时（秒）','mean_graph_update_series_s'),
              ('客户端调用生成的总用时（秒）','mean_generate_series_s'),
              ('相对 GPU-only 的倍率','speedup_over_gpu'),('相对 KVFlow graph 的倍率','speedup_over_kvflow'),
              ('独立测量次数','independent_series')]
        for title,field in rows:
            vals=[metrics[k].get(field) for k in arms]
            page.append(f'| {title} | '+' | '.join('—' if v is None else str(v) if isinstance(v,int) else f'{v:.3f}' for v in vals)+' |')
        page.append('')
        for key,check in result['output_comparisons'].items():
            page.append(f"- {key} 两次回放的完整序列相同 {check['equal_requests']}/{check['total_requests']}，"
                        f"相同位置的输出 token 为 {check['matching_token_positions']}/{check['output_token_positions']}。")
        page.append('')
    (out/'latency.md').write_text('\n'.join(page)+'\n')
    return results

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--runs',type=Path,default=here/'runs-8b')
    p.add_argument('--out',type=Path,default=here/'summary-8b')
    args=p.parse_args()
    data=aggregate(args.runs,args.out)
    print(json.dumps({k:v['arms'] for k,v in data.items()},indent=2))
