"""Report Fig. 4 normalized speedup and exact-output controls for completed PP runs."""
import json
from pathlib import Path
import statistics

here=Path(__file__).resolve().parent

def read(path):
    return json.loads(path.read_text())

def summarize(cohort):
    folder=here/cohort
    pairs=read(folder/'comparison.json')
    metrics={}
    ratios={}
    for arm in ('gpu','kvflow','hmm'):
        trial=folder/arm
        if not (trial/'summary.json').is_file():
            continue
        summary=read(trial/'summary.json')
        spec=read(trial/'spec.json')
        pools=read(trial/'pool-sizes.json')
        assert pools['allocated_gpu_tokens']==[10240]*3
        if arm!='gpu':
            assert sorted(n for _,n in pools['device_host_token_pairs'])==[88778,93005,93005]
        assert summary['requests']==10*spec['rounds'] and summary['generated_tokens']==32*summary['requests']
        rows=[json.loads(line) for line in (trial/'requests.jsonl').read_text().splitlines()]
        raw_log=(trial/'server.log').read_text()
        assert not any(term in raw_log for term in ['PP HMM layout mismatch', 'Scheduler hit an exception'])
        # Only the frontend-visible scheduler reports internal states for this DP=1 deployment.
        states=read(trial/'internal-after.json')
        metrics[arm]=dict(elapsed_s=summary['ten_round_series_s'],per_ten_stage_workflow_s=summary['round_latency_s'],
                          mean_ten_stage_workflow_s=summary['mean_round_s'],within_series_sd_s=summary['within_series_round_sd_s'],
                          requests=summary['requests'],tokens=summary['generated_tokens'],graph_updates=summary['graph_updates'],
                          client_graph_seconds=sum(r['graph_s'] for r in rows if arm=='kvflow'),
                          cached_tokens=summary['cached_tokens'],gpu_slots=10240,host_slots=pools['device_host_token_pairs'],
                          reported_policy_states=[s['hmm_cache_stats'] for s in states if 'hmm_cache_stats' in s])
    for base in ('gpu','kvflow'):
        if base in metrics:
            ratios[base]={arm:metrics[base]['elapsed_s']/v['elapsed_s'] for arm,v in metrics.items()}
    return dict(cohort=cohort,metrics=metrics,speedup_over=ratios,pairwise_comparisons=pairs)

def run():
    pilot=summarize('pilot-10240')
    series=summarize('series-10240')
    assert set(series['metrics'])=={'gpu','kvflow','hmm'}
    doc=dict(model='Qwen2.5-32B',precision='bfloat16',hardware='3x RTX 4090 24GB PP=3',
             profile='fig4-4096-32-b1',local_trace_sha256=read(here/'series-10240/hmm/spec.json')['source_jsonl_sha256'],
             chronological_arms=['pilot: kvflow, hmm','full series: hmm, kvflow, gpu'],
             independent_full_series_per_arm=1,pilot=pilot,full_series=series)
    (here/'result.json').write_text(json.dumps(doc,indent=2)+'\n')
    md=['# 三卡 Qwen2.5-32B 的图 4 单分支对照','',
        '使用同一份 4096 固定、32 动态、32 输出的十阶段本地轨迹。每个角色预热两次，每个策略在独立服务中运行十轮，合计 100 请求、3200 个输出 token。机器为三张 RTX 4090，64 层按 21、22、21 划分，三臂每阶段 GPU 均实际分配 10,240 token，原版与 HMM 每阶段各分配 8 GB host 缓存。计时包含原版的图更新。','',
        '| 策略 | 十轮总耗时（秒） | 平均单轮（秒） | 轮间标准差（秒） | 相对 GPU-only | 相对带图 KVFlow |',
        '| --- | ---: | ---: | ---: | ---: | ---: |']
    for arm,label in [('gpu','GPU-only SGLang'),('kvflow','带图 KVFlow'),('hmm','无图 HMM')]:
        s=series['metrics'][arm];r=series['speedup_over']
        md.append(f"| {label} | {s['elapsed_s']:.3f} | {s['mean_ten_stage_workflow_s']:.3f} | {s['within_series_sd_s']:.3f} | {r['gpu'][arm]:.4f}× | {r['kvflow'][arm]:.4f}× |")
    k=series['speedup_over']['kvflow']['hmm']
    md.extend(['',f"HMM 相对带图 KVFlow 的速度比为 {k:.4f}×。每个策略测得一个完整十轮系列，表内标准差描述该系列里十个 workflow 的波动，同一配置跨系列的标准差仍未知。",
               '', '| 配对 | 完全一致的请求 | 相同位置 token |','| --- | ---: | ---: |'])
    for pair,v in series['pairwise_comparisons'].items():
        md.append(f"| {pair} | {v['identical_requests']}/{v['requests']} | {v['identical_token_positions']}/{v['tokens']} |")
    p=pilot['pairwise_comparisons']['hmm/kvflow']
    stats=series['metrics']['hmm']['reported_policy_states'][0]
    md.extend(['',f"先行十请求检查中，HMM 和 KVFlow 的 {p['identical_token_positions']} 个生成 token 全部相同。完整系列的服务记录到 {stats.get('observations',0)} 次 HMM 观察、{stats.get('prefetches',0)} 次成功发起的预取、{stats.get('prefetch_tokens',0)} 个预取 token。这是服务返回的一份调度器计数，各 GPU 的本地 KV 层不同。",'','[原始配对结果](series-10240/comparison.json) · [完整数字](result.json) · [测量与源码](README.md)'])
    (here/'RESULT.md').write_text('\n'.join(md)+'\n')

if __name__=='__main__':
    run()
