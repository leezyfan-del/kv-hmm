"""Compare the adaptive request-local HMM proposer to the registered and reference controls."""
import argparse
import json
from pathlib import Path
import subprocess
import sys


HERE=Path(__file__).resolve().parent
VERIFIED=HERE.parent
ROOT=VERIFIED.parents[3]
SOURCE=ROOT/'runtime/kvflow-hmm-lag-draft'
REV='40cec2cf151e19602d7f21e0d4971ca31e572be1'
REGISTERED=VERIFIED/'long-b1-reverse'
REF=VERIFIED/'long-b1-reference-followup'
ARM='hmm-adaptive-refresh'
CMD=[sys.executable,'-u',str(VERIFIED/'run.py'),'--device','1','--profile','fig4-4096-256-b1','--cohort',HERE.name,
     '--rounds','10','--width','31','--arm',ARM,'--candidate-source',str(SOURCE),'--candidate-revision',REV]
CONTROLS={'GPU-only':REGISTERED/'gpu','原图 KVFlow':REGISTERED/'kvflow','HMM + period':REGISTERED/'hmm-period-refresh',
          'HMM + reference':REF/'hmm-reference-refresh'}


def read(p):
    return json.loads(p.read_text())


def write(p,m):
    p.write_text(json.dumps(m,indent=2,ensure_ascii=False)+'\n')


def audit():
    path=HERE/ARM
    launch=read(path/'launch.json')
    assert launch['source_commit']==REV and launch['environment']['CUDA_VISIBLE_DEVICES']=='1'
    config=read(path/'server-config.json')
    assert config['verified_repeat_refresh'] and config['verified_repeat_gate']=='adaptive' and config['verified_repeat_tokens']==31
    assert config['hicache_size']==12 and config['max_total_tokens']==13920 and config['disable_cuda_graph'] and config['disable_overlap_schedule']
    elapsed=read(path/'summary.json')['ten_round_series_s']
    load=lambda p:[json.loads(line) for line in (p/'requests.jsonl').read_text().splitlines()]
    rows=load(path)
    assert len(rows)==100 and all(len(x['output_ids'])==256 for x in rows)
    pairs={}
    for k,base in CONTROLS.items():
        ref=load(base);diff=[];equal=0
        for x,y in zip(rows,ref,strict=True):
            assert all(x[field]==y[field] for field in ('rid','agent','round','stage','prompt_sha256','prompt_tokens','finish_reason'))
            bad=[i for i,(u,v) in enumerate(zip(x['output_ids'],y['output_ids'],strict=True)) if u!=v]
            equal+=256-len(bad)
            if bad:
                diff.append(dict(rid=x['rid'],first_mismatch_index=bad[0],different_positions=len(bad)))
        s=read(base/'summary.json')['ten_round_series_s']
        pairs[k]=dict(series_s=s,speedup=s/elapsed,exact_sequences=100-len(diff),exact_positions=equal,differences=diff)
    state=read(path/'internal-after.json')[0]
    counter=state['verified_decode_stats']
    result=dict(source_revision=REV,series_s=elapsed,requests=len(rows),checked_generated_tokens=25600,
                cached_tokens=sum(x['cached_tokens'] for x in rows),verifier=counter,agent_hmm=state.get('hmm_cache_stats'),comparisons=pairs)
    write(HERE/'comparison.json',result)
    table='\n'.join(f"| {k} | {v['series_s']:.3f} | {v['speedup']:.4f}× | {v['exact_sequences']}/100 | {v['exact_positions']:,}/25,600 |" for k,v in pairs.items())
    (HERE/'README.md').write_text(f"""# 隐状态表示重复周期的探索臂

GPU1 以提交 40cec2c 运行原始 4096/256/256 单分支合成轨迹。十轮总用时 **{elapsed:.3f} 秒**，100 个请求的总输出 25,600 token。提议器对本请求已提交的 token 做 Forward 更新，在一个背景状态和八个周期状态间保留概率。周期证据足够时草拟周期块，其余情况使用请求内引用器。随后由目标模型核验草稿；统计的是实际在线请求。

验证器记录了 **{counter.get('lag_proposals',0)}** 次周期草稿提议和 **{counter.get('reference_proposals',0)}** 次引用草稿提议；实际提交目标的验证批次数 {counter.get('verified_batches',0)}，验证提议 token 数 {counter.get('proposed_tokens',0)}，额外提交 token 数 {counter.get('extra_tokens',0)}。当前计数器没有将通过验证的 token 分摊回两个提议器。[原始计数和逐条校验](comparison.json)

| 同输入对照 | 对照总时间，秒 | 自适应臂相对对照 | 完整输出相同 | 输出位置相同 |
| --- | ---: | ---: | ---: | ---: |
{table}

所有臂在同一张 RTX 4090、同一模型、输入、GPU KV 上限与生成参数下运行。周期和引用对照也使用 agent 级 HMM 缓存与修复后的验证器。自适应候选来自不同冻结提交，其中还包含验证执行路径的重构，因此跨提交的时间差无法全部归因于隐状态选择。每种探索臂只有一个进程。[运行前设置](design.json) · [同缓存引用对照](../long-b1-reference-followup/README.md) · [GPU-only 与原图对照](../long-b1-reverse/README.md)
""")
    print(elapsed,counter,{k:(v['speedup'],v['exact_sequences']) for k,v in pairs.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--execute',action='store_true')
    parser.add_argument('--audit',action='store_true')
    args=parser.parse_args()
    git=['git','-C',str(SOURCE)]
    assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==REV
    assert not subprocess.check_output(git+['status','--porcelain'])
    parent_design=read(REGISTERED/'design.json')
    design=dict(phase='exploratory, after predeclared three arms and separate reference arm',candidate_commit=REV,
                command=CMD,source_gzip_sha256=parent_design['source_gzip_sha256'],expected_device_uuid=parent_design['device_uuid'],
                metric='Complete ten serial workflow duration on 100 requests and 25,600 output tokens.',
                channels=['Nine-state request-local lag HMM over already committed output','Fallback to request-local reference HMM'],
                controls={k:str(v) for k,v in CONTROLS.items()})
    if (HERE/'design.json').exists():
        assert read(HERE/'design.json')==design
    else:
        write(HERE/'design.json',design)
    if args.execute:
        assert (REF/'comparison.json').is_file()
        with (HERE/'driver.log').open('x') as out:
            rc=subprocess.run(CMD,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT).returncode
        write(HERE/'status.json',{ARM:rc})
        if rc: sys.exit(rc)
    if args.execute or args.audit:
        audit()
