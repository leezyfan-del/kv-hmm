"""Compare the fresh reverse-order pair and the previous independent full series."""
import json
from pathlib import Path

here=Path(__file__).resolve().parent
old=here.parent/'pp3'

def read(path):
    return json.loads(path.read_text())

def run():
    old_result=read(old/'result.json')['full_series']
    new_pair=read(here/'reverse/comparison.json')['hmm/kvflow']
    times=new_pair['elapsed_s']
    old_hmm=old_result['metrics']['hmm']['elapsed_s']
    old_kvflow=old_result['metrics']['kvflow']['elapsed_s']
    old_gpu=old_result['metrics']['gpu']['elapsed_s']
    stats=read(here/'reverse/hmm/internal-after.json')[0]['hmm_cache_stats']
    pilot=read(here/'pilot/comparison-to-original.json')
    assert len(pilot['checks'])==10 and all(r['exact'] for r in pilot['checks'])
    assert new_pair['requests']==100 and new_pair['tokens']==3200 and stats['pp_compact_headers']>0
    checks={}
    for old_arm in ['gpu','kvflow','hmm']:
        before=[json.loads(line) for line in (old/'series-10240'/old_arm/'requests.jsonl').read_text().splitlines()]
        after=[json.loads(line) for line in (here/'reverse/hmm/requests.jsonl').read_text().splitlines()]
        assert len(before)==len(after)==100
        assert all(all(x[k]==y[k] for k in ['rid','round','stage','agent','prompt_sha256','finish_reason']) for x,y in zip(before,after,strict=True))
        checks[old_arm]=dict(requests=sum(x['output_ids']==y['output_ids'] for x,y in zip(before,after,strict=True)),
                         tokens=sum(a==b for x,y in zip(before,after,strict=True) for a,b in zip(x['output_ids'],y['output_ids'],strict=True)))
    speedup=times['kvflow']/times['hmm']
    ratio_old=old_kvflow/old_hmm
    doc=dict(profile='fig4-4096-32-b1',device='3x RTX4090 PP3',fresh_order=['kvflow','hmm_compact'],
             old_order=['hmm_full','kvflow','gpu'],elapsed_s=times,speedup_vs_fresh_kvflow=speedup,
             normalized_vs_prior_gpu_only={k:old_gpu/v for k,v in times.items()},
             fresh_kvflow_elapsed_change_percent=100*(times['kvflow']/old_kvflow-1),
             compact_vs_prior_hmm_elapsed_change_percent=100*(times['hmm']/old_hmm-1),
             prior_full_protocol_speedup_vs_kvflow=ratio_old,prior_hmm_elapsed_s=old_hmm,prior_kvflow_elapsed_s=old_kvflow,
             prior_gpu_only_elapsed_s=old_gpu,matched_requests=new_pair['identical_requests'],
             matched_tokens=new_pair['identical_token_positions'],fresh_mismatches=new_pair['mismatches'],
             output_agreement_with_previous_series=checks,reported_scheduler_stats=stats,compact_pilot_headers=pilot['compact_actual_headers'])
    (here/'result.json').write_text(json.dumps(doc,indent=2)+'\n')
    result=('单次反序对照测得较短耗时' if speedup>1 else '单次反序对照测得较长耗时' if speedup<1 else '单次反序对照测得相同耗时')
    lines=['# 紧凑传输的完整图 4 对照','',
           '三张 RTX 4090 以流水并行运行 Qwen2.5-32B。固定使用同一份本地 4096/32/32 输入、10,240 GPU token 和每阶段 8 GB host 预算。每臂启动新服务并预热，再计时一百个请求、十轮十阶段工作流。','',
           '| 系列和执行顺序 | 原版 KVFlow（秒） | HMM（秒） | HMM 对同系列 KVFlow |',
           '| --- | ---: | ---: | ---: |',
           f'| 前一次，完整协议 HMM → 原版 | {old_kvflow:.3f} | {old_hmm:.3f} | {ratio_old:.4f}× |',
           f'| 本次，原版 → 紧凑协议 HMM | {times["kvflow"]:.3f} | {times["hmm"]:.3f} | {speedup:.4f}× |','',
           f'{result}。两次相同原版跨系列的耗时变化为 {doc["fresh_kvflow_elapsed_change_percent"]:+.2f}%，新 HMM 相对先前完整协议的耗时变化为 {doc["compact_vs_prior_hmm_elapsed_change_percent"]:+.2f}%。两种协议分别各有一套完整系列，区分时序变化和传输本身的贡献还需要重复配对测量。复用上一轮 GPU-only 的 {old_gpu:.3f} s 作为外部参照，本次原版和 HMM 分别是 {old_gpu/times["kvflow"]:.4f}× 和 {old_gpu/times["hmm"]:.4f}×。','',
           f'本次两臂同输入、相同结束原因的请求中，{new_pair["identical_requests"]}/100 份输出逐 token 相同，{new_pair["identical_token_positions"]}/3200 个位置相同。服务实际报告 {stats["pp_compact_headers"]} 个紧凑头、{stats.get("prefetches",0)} 次预取和 {stats.get("prefetch_tokens",0)} 个预取 token。这是一份调度器计数。先行十请求的紧凑协议也与上轮原版 pilot 全部相同。','',
           '[可复核结果](result.json) · [本轮逐请求配对](reverse/comparison.json) · [逐字段验证及 CPU 测试](README.md)']
    (here/'RESULT.md').write_text('\n'.join(lines)+'\n')

if __name__=='__main__':
    run()
