"""Publish the complete 64-lane series, strict token checks and the achieved resource budgets."""
from pathlib import Path
from collections import Counter
from datetime import datetime
import argparse
import json
import re
import statistics
from itertools import combinations

HERE=Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def bounds(array):
    return [min(array),statistics.median(array),max(array)]


def paired_if_complete(path):
    completed={k:read(path/k/'summary.json') for k in ('gpu','kvflow','hmm') if (path/k/'summary.json').exists()}
    failed={k:read(path/k/'failure.json') for k in ('gpu','kvflow','hmm') if (path/k/'failure.json').exists()}
    assert set(completed)|set(failed)=={'gpu','kvflow','hmm'} and not (set(completed)&set(failed))
    samples={k:{r['rid']:r for r in rows(path/k/'heldout-1-requests.jsonl')} for k in completed}
    comparisons={}
    for l,r in combinations(completed,2):
        assert len(samples[l])==len(samples[r])==640 and samples[l].keys()==samples[r].keys()
        same=0; changed=[]
        for rid,x in samples[l].items():
            y=samples[r][rid]
            assert all(x[k]==y[k] for k in ('owner','workflow','stage','agent','prompt_sha256','input_tokens','finish_reason'))
            pairs=list(zip(x['output_ids'],y['output_ids'],strict=True))
            assert len(pairs)==256
            same+=sum(a==b for a,b in pairs)
            if x['output_ids']!=y['output_ids']:
                i=next(i for i,(a,b) in enumerate(pairs,1) if a!=b)
                changed.append(dict(rid=rid,first_different_token=i,left_id=x['output_ids'][i-1],right_id=y['output_ids'][i-1]))
        comparisons[f'{l}/{r}']=dict(exact_requests=640-len(changed),changed=changed,
            first_difference_position_histogram=dict(sorted(Counter(x['first_different_token'] for x in changed).items())),identical_token_positions=same,
            full_token_positions=163840,elapsed_ratio=completed[l]['inclusive_group_s']/completed[r]['inclusive_group_s'])
    data=dict(modes=completed,failed=failed,paired=comparisons,normalized_gpu_only_makespan={
        k:completed['gpu']['inclusive_group_s']/m['inclusive_group_s'] for k,m in completed.items() if 'gpu' in completed})
    (path/'comparison.json').write_text(json.dumps(data,indent=2)+'\n')
    return data


def analyze(path):
    data=paired_if_complete(path)
    results={}
    for name,m in data['modes'].items():
        d=path/name
        rs=rows(d/'heldout-1-requests.jsonl')
        tr=rows(d/'calibration-0-requests.jsonl')
        wu=rows(d/'warmup.jsonl')
        c=read(d/'calibration.json')
        config=read(d/'server-config.json')
        assert len(tr)==len(rs)==640 and len(wu)==1280 and len({r['agent'] for r in rs})==640
        assert [r['rid'] for r in wu]==[f'warm-{k}-{role}' for role in read(path/'frozen-model.json')['warmup_role_order'] for k in range(2)]
        assert all(len(r['output_ids'])==1 for r in tr+wu) and all(len(r['output_ids'])==256 for r in rs)
        dx=Counter(r['cached_tokens'] for r in rs);ln=Counter(r['finish_reason']['type'] for r in rs)
        assert ln=={'length':640}
        observed=Counter()
        by={}
        for row in rs:by.setdefault(row['owner'],[]).append(row)
        assert len(by)==64 and all([entry['stage'] for entry in g]==list(range(10)) for g in by.values())
        for group in by.values():
            for u,v in zip(group,group[1:]):assert v['start_s']>=u['end_s']
        points=sorted([(r['start_s'],1) for r in rs]+[(r['end_s'],-1) for r in rs])
        n=0;prev=0.
        for t,ch in points:
            observed[n]+=t-prev;prev=t;n+=ch
        makespan=m['inclusive_group_s']
        text=(d/'server.log').read_text(errors='replace')
        stamps=re.findall(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]',text)
        native=(datetime.fromisoformat(stamps[-1])-datetime.fromisoformat(stamps[0])).total_seconds()
        final=read(d/'server-final.json')['internal_states'][0]
        results[name]=dict(source_commit=read(d/'launch.json')['source_commit'],gpu=read(d/'launch.json')['environment']['CUDA_VISIBLE_DEVICES'],
          real_gpu_slots=config['max_total_num_tokens'],configured_admission=config['max_running_requests'],reported_host_gpu_slots=m['actual_pool_slots'],
          calibration_s=c['inclusive_group_s'],warmup_s=m['warmup_s'],native_server_lifetime_s=native,
          issued_independent_workflows=len(by),steps_per_workflow=10,requests=len(rs),output_tokens=m['generated'],
          group_s=makespan,last_reply_s=m['last_completion_s'],mean_workflow_s=m['mean_workflow_s'],
          median_workflow_s=m['median_workflow_s'],p95_workflow_s=m['workflow_p95_s'],
          req_s=640/makespan,output_tokens_s=m['generated']/makespan,relative_gpu_only=data['normalized_gpu_only_makespan'][name],
          relative_kvflow=(data['modes']['kvflow']['inclusive_group_s']/makespan if 'kvflow' in data['modes'] else None),
          peak_client_inflight=m['peak_client_inflight'],time_weighted_client_inflight=sum(k*v for k,v in observed.items())/makespan,
          native_peak_decode=m['scheduler_peak_sampled_real_decode'],native_peak_queue=m['scheduler_peak_queue'],
          sampled_decode_histogram=m['decode_periodic_samples'],prefill_histogram=m['prefill_shapes'],cached_tokens=m['cached_tokens'],
          cache_hit_length_distribution=dict(dx),http_cached_above_prompt=sum(v for k,v in dx.items() if k>1280),
          all_phases_retracted_requests=sum(map(int,re.findall(r'#retracted_reqs: (\d+)',text))),graph_updates=m['graph_updates'],graph_http_s=m['graph_http_s'],
          stop_types=dict(ln),hmm_stats_including_all_phases=final.get('hmm_cache_stats',{}))
    usage=[row for f in sorted(path.glob('resources*.jsonl')) for row in rows(f)]
    hoststat={} if not usage else dict(cgroup_limit_gib=usage[0]['cgroup_limit']/2**30,
        system_available_min_gib=min(r['host_available_kib'] for r in usage)/2**20,cgroup_peak_sampled_gib=max(r['cgroup_memory_current'] for r in usage)/2**30,
        gpu_peak_sampled_mib=max(r['gpu_used_mib'] for r in usage))
    service_times={}
    for n in (*results,*data['failed']):
        source=(path/n/'server.log').read_text(errors='replace')
        stamps=re.findall(r'\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\]',source)
        service_times[n]=(datetime.fromisoformat(stamps[0]),datetime.fromisoformat(stamps[-1]))
    total=(max(v[1] for v in service_times.values())-min(v[0] for v in service_times.values())).total_seconds()
    report=dict(modes=results,failed=data['failed'],comparisons=data['paired'],sampled_resources=hoststat,
                first_to_last_native_log_seconds_including_interarm_gaps=total,
                native_observed_duration_s={k:(b-a).total_seconds() for k,(a,b) in service_times.items()})
    (path/'audit.json').write_text(json.dumps(report,indent=2)+'\n')
    lines=['# 图 5 完整 64 路工作流的本机实测','',
       'RTX 4090 单卡，Llama-3.1-8B BF16。每臂 64 个独立工作流同时启动，每个工作流收到自己的前一步生成结果即执行下一步。每个完成臂实测十个阶段、640 个真实 HTTP 生成请求、163840 个输出 token。','',
       '| 策略 | 整组秒数 | 最后生成返回秒数 | 相对 GPU-only | 相对有图 KVFlow | 输出 token/s | 单工作流均值 / P95 秒 | 缓存命中 token |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,r in results.items():
        relative_graph='—' if r['relative_kvflow'] is None else f"{r['relative_kvflow']:.4f}×"
        lines.append(f"| {k} | {r['group_s']:.3f} | {r['last_reply_s']:.3f} | {r['relative_gpu_only']:.4f}× | {relative_graph} | {r['output_tokens_s']:.1f} | {r['mean_workflow_s']:.1f} / {r['p95_workflow_s']:.1f} | {r['cached_tokens']} |")
    for k,failure in data['failed'].items():
        lines.append(f"| {k} | 设备 KV 分配失败（{failure['finished_heldout_requests']}/640 完成） | — | — | — | — | — | — |")
    lines.extend(['','以同一 rid 核对具体角色、实例、阶段、完整输入 SHA、长度停止原因以及每个输出 ID。每份原始输入为 1280 token，完成臂各有 640 次长度停止。','',
                  '| 配对 | 完全相同的输出序列 | 完全相同的输出 token 位置 |',
                  '|---|---:|---:|'])
    for key,r in data['paired'].items():
        lines.append(f"| {key} | {r['exact_requests']}/640 | {r['identical_token_positions']}/163840 |")
    for k,cmp in data['paired'].items():
        if cmp['changed']:
            pos=cmp['first_difference_position_histogram']
            lines.extend(['',f"在 {k} 的 {len(cmp['changed'])} 个分歧请求中，{pos.get(1,0)} 个从第一个输出 token 开始不同，{pos.get(2,0)} 个从第二个开始。原始记录没有对应的目标 logits 或逐块 KV，无法仅以这些汇总确定分歧原因。"])
    lines.extend(['','| 策略 | HTTP 在途峰值 | GPU 真实运行序列采样峰值 | 队列采样峰值 | 校准秒数 | 固定前缀预热秒数 | 图更新次数 / HTTP 秒 |',
                  '|---|---:|---:|---:|---:|---:|---:|'])
    for k,r in results.items():
        lines.append(f"| {k} | {r['peak_client_inflight']} | {r['native_peak_decode']} | {r['native_peak_queue']} | {r['calibration_s']:.1f} | {r['warmup_s']:.1f} | {r['graph_updates']} / {r['graph_http_s']:.2f} |")
    lines.extend(['','所有臂配置 32768 个设备 KV 槽，实际工作流在途 64；所有工作流合计 640 个不同角色 ID。每臂相同校准和预热，HMM 在首次正式测试发出前仅以 GPU-only 的 640 份独立校准记录拟合并冻结。两侧分层缓存的原生引擎分配均经过日志核对。图控制用单一有序通道表示全部 64 条工作流的当前位置。纯吞吐及整组耗时可从同预算回放比较；若配对含不等输出，则该对比不能计作等输出加速。此处只有一轮完整留出。','',
       '[原始输出与差异索引](comparison.json) · [校准和核验步骤](../README.md) · [并发、缓存与资源](audit.json) · [训练依据](frozen-model.json)'])
    over=[(k,r) for k,r in results.items() if r['http_cached_above_prompt']]
    for name,r in over:
        lines.extend(['',f"{name} 有 {r['http_cached_above_prompt']} 个 HTTP 回复的累计 cached_tokens 超过 1280 个输入 token，全部阶段日志共记录 {r['all_phases_retracted_requests']} 次请求撤回。原生代码的 retraction 清零 already_computed 并在下一次 prefill 累加 cached_tokens，因此表中是原始 HTTP 计数，可能对重复入场的同一前缀多次计数。各命中长度另存 audit.json。"])
    if 'kvflow' in data['failed']:
        f=data['failed']['kvflow']
        lines.extend(['','## 原有图 KVFlow 的设备 KV 分配失败','',
            f"原版完成 {f['real_calibration_requests']} 次校准和 {f['prewarm_requests']} 次固定前缀预热，随后在首批真实测试请求的 prefill 申请 256 个设备 KV 槽时失败。日志显示可用 {f['free_slots']} 槽、计为可驱逐 {f['reported_evictable_slots']} 槽；逐叶驱逐在忽略 holding 后仍未找到可供驱逐的叶。根因尚未缩小到某个具体引用。树的错误诊断又因字符串没有 hit_cnt 属性抛出 AttributeError。引擎终止后客户端报告 HTTP 连接关闭。", '',
            f"容器内核的 oom 和 oom_kill 累计计数均为 {f['kernel_cgroup_memory_events_after']['oom_kill']}，没有系统内存 OOM 杀进程记录。原引擎未完成任何留出输出；其整组时延、输出吞吐及 HMM 对该臂的加速比均缺失。",
            '', '[完整原生报错](kvflow/allocation-failure.log) · [失败标记与分配预算](kvflow/failure.json) · [原图服务全日志](kvflow/server.log)'])
    lines.extend(['','从第一个服务首次原生日志时间戳至最后一个服务末次时间戳，含服务载入、校准、预热、正式测量与中间启停间隔，共 '+str(round(total))+' 秒（日志分辨率 1 秒）。各臂独立日志跨度为 '+ '、'.join(f"{k} {v:.0f} 秒" for k,v in report['native_observed_duration_s'].items())+'。'])
    (path/'RESULT.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=HERE/'measured')
    analyze(p.parse_args().out)
