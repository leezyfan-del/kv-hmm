"""Explore the repaired per-request reference predictor with all long-B1 controls preserved."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys


HERE=Path(__file__).resolve().parent
VERIFIED=HERE.parent
REGISTERED=VERIFIED/'long-b1-reverse'
spec=importlib.util.spec_from_file_location('registered_runner',REGISTERED/'run.py')
runner=importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)
ARM='hmm-reference-refresh'
FILES={'GPU-only':REGISTERED/'gpu','原图 KVFlow':REGISTERED/'kvflow','HMM + period + refresh':REGISTERED/'hmm-period-refresh',
       '原图 + period + refresh (首轮)':VERIFIED/'long-b1/kvflow-period-refresh'}


def data(directory):
    return [json.loads(s) for s in (directory/'requests.jsonl').read_text().splitlines()]


def design():
    source=runner.read(REGISTERED/'design.json')
    value=dict(kind='exploratory, planned after the three-arm registration; separate new process',
               source_gzip_sha256=source['source_gzip_sha256'],commit=runner.COMMITS['kvflow-hmm-verify-repair'],
               profile=runner.PROFILE,arm=ARM,device=1,uuid=runner.GPU_UUID,requests=100,output_tokens=25600,
               width=31,gpu_slots=13920,hierarchical_host_decimal_gb=12,main_metric='10 serial workflow makespans',
               role_cache='same graph-free role-HMM as the repaired HMM + period control',
               proposal='Use current prompt and only currently committed output token IDs with ReferenceDraft and its repetitive confidence gate; no future output IDs or other requests feed proposals.',
               controls={k:str(v) for k,v in FILES.items()})
    p=HERE/'design.json'
    if p.exists():
        assert runner.read(p)==value
    else:
        runner.write(p,value)


def audit():
    exp=HERE/ARM
    rec=data(exp)
    assert len(rec)==100
    launch=runner.read(exp/'launch.json')
    assert launch['source_commit']==runner.COMMITS['kvflow-hmm-verify-repair']
    assert launch['environment']['CUDA_VISIBLE_DEVICES']=='1'
    cfg=runner.read(exp/'server-config.json')
    assert cfg.get('verified_repeat_refresh') and cfg['verified_repeat_gate']=='reference' and cfg['verified_repeat_tokens']==31
    elapsed=runner.read(exp/'summary.json')['ten_round_series_s']
    state=runner.read(exp/'internal-after.json')[0]
    pairs={}
    for label, directory in FILES.items():
        baseline=data(directory)
        assert len(baseline)==100
        diff=[];n=0
        for a,b in zip(baseline,rec,strict=True):
            fields=('rid','agent','round','stage','prompt_sha256','prompt_tokens','finish_reason')
            assert all(a[k]==b[k] for k in fields) and len(a['output_ids'])==len(b['output_ids'])==256
            indices=[i for i,(u,v) in enumerate(zip(a['output_ids'],b['output_ids'])) if u!=v]
            n+=256-len(indices)
            if indices:
                diff.append(dict(rid=a['rid'], first_mismatch=indices[0],different_positions=len(indices)))
        sec=runner.read(directory/'summary.json')['ten_round_series_s']
        pairs[label]=dict(complete_sequences=100-len(diff),matched_positions=n,mismatches=diff,base_series_s=sec,
                          reference_speedup=sec/elapsed)
    out=dict(series_s=elapsed,pairs=pairs,verification=state.get('verified_decode_stats'),
             role_model=state.get('hmm_cache_stats'),cached_tokens=sum(r['cached_tokens'] for r in rec))
    runner.write(HERE/'comparison.json',out)
    table='\n'.join(f"| {k} | {v['base_series_s']:.3f} | {v['reference_speedup']:.4f}× | {v['complete_sequences']}/100 | {v['matched_positions']:,}/25,600 |" for k,v in pairs.items())
    (HERE/'README.md').write_text(f"""# 长输出合成轨迹上的引用验证

在预登记三臂完成之后独立启动一个探索进程。GPU1、Llama-3.1-8B BF16、原始输入、缓存预算、greedy 参数、预热规则、提议宽度 31 和修复提交 470096a 与周期对照相同。采用与自然 FinQA 验证相同的请求内引用提议器和双状态置信门控。当前请求的输入与已提交输出是提议来源。此次 100 个请求完成 25,600 个输出 token，十轮总时 **{elapsed:.3f} 秒**，匹配 {out['cached_tokens']:,} 个缓存 token。

| 对照 | 对照十轮秒数 | 引用臂相对对照的速度 | 完整输出全等 | 等同 token 位置 |
| --- | ---: | ---: | ---: | ---: |
{table}

HMM 周期臂与本臂使用相同的 agent 缓存策略；差异包含了引用提议器及其置信门控。每种引用配置在该数据上只有一个独立进程。原登记三臂报告保留原顺序和分母，外加的探索臂未并入其预登记主比较。[逐请求一致性与运行计数](comparison.json) · [探索设置](design.json) · [三臂主报告](../long-b1-reverse/README.md)
""")
    print(elapsed,[(k,v['reference_speedup'],v['complete_sequences']) for k,v in pairs.items()])


if __name__=='__main__':
    opts=argparse.ArgumentParser(description=__doc__)
    opts.add_argument('--execute',action='store_true')
    opts.add_argument('--audit',action='store_true')
    args=opts.parse_args()
    design()
    if args.execute:
        assert runner.read(REGISTERED/'status.json')=={a:0 for a in runner.ORDER}
        runner.HERE=HERE
        rc=runner.run_arm(ARM)
        runner.write(HERE/'status.json',{ARM:rc})
        if rc:
            sys.exit(rc)
    if args.execute or args.audit:
        audit()
