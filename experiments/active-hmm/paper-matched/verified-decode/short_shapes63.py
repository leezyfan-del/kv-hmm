"""Run the registered 4096/32 single-branch Figure 4 comparator on GPU1."""
from collections import Counter
import gzip
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import statistics
import struct
import subprocess
import sys


V=Path(__file__).resolve().parent;ROOT=V.parents[3]
SOURCE=ROOT/'runtime/kvflow-hmm-delivery'
REV='c97fc50b9fa01a24f488b80db6ca5bd957a4d84c';BASE='1224da8efbd4c75ee84d20815ac171ccb25939d8'
H='hmm-adaptive-refresh';G='kvflow-adaptive-refresh';ORDER=['kvflow',H,G,'gpu']
TITLE={'kvflow':'原图普通解码',H:'HMM 缓存 + 自适应验证',G:'图缓存 + 自适应验证','gpu':'GPU-only'}
PROFILES=[('short4096-b1-delivery63','fig4-4096-32-b1',12)]


def read(p):return json.loads(p.read_text())
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]


def workload(profile):
    data=ROOT/'datasets/synthetic'
    m=next(r for r in read(data/'manifest.json') if r['profile']==profile)
    image=(data/m['file']).read_bytes(); assert hashlib.sha256(image).hexdigest()==m['sha256']
    shape=json.loads(gzip.decompress(image))
    assert len(shape['stages'])==10 and all(len(stage)==1 for stage in shape['stages'])
    expected=[]
    for ri,seq in enumerate(shape['runs'],1):
        for si,call in enumerate(seq,1):
            agent=call['agent'];ids=shape['agents'][agent]+call['suffix']
            assert shape['stages'][si-1]==[agent]
            digest=hashlib.sha256(struct.pack('<'+'I'*len(ids),*ids)).hexdigest()
            expected.append((f'{profile}-invocation-{ri}-stage-{si}',ri,si,agent,digest,len(ids)))
    assert len(expected)==100
    return m,expected


def design(cohort,profile,host):
    for path,head in ((SOURCE,REV),(ROOT/'runtime/kvflow-ab-baseline',BASE)):
        assert subprocess.check_output(['git','-C',path,'rev-parse','HEAD'],text=True).strip()==head
        assert not subprocess.check_output(['git','-C',path,'status','--porcelain'])
    d=V/cohort;d.mkdir(exist_ok=True)
    manifest,_=workload(profile);ctx=manifest['fixed_tokens']+96
    record=dict(input=manifest,device=1,cohort=cohort,order=ORDER,width=63,admission=32,context=ctx,
                gpu_slots=3*ctx,host_decimal_gb=host,requested_tokens_per_arm=3200,warmups=2,
                ordinary_source_commit=BASE,delivery_commit=REV,model='Meta-Llama-3.1-8B BF16',
                timer='whole serial 10-stage workflow, ten rounds, includes graph requests on the graph arms',
                replicas='one new process per arm, no timing-based selection')
    p=d/'design.json'
    if p.exists():assert read(p)==record
    else:write(p,record)


def run(cohort,profile,host):
    d=V/cohort
    status={}
    for arm in ORDER:
        cmd=[sys.executable,'-u',str(V/'run.py'),'--device','1','--cohort',cohort,'--profile',profile,
             '--rounds','10','--width','63','--admission','32','--host-gb',str(host),'--candidate-source',str(SOURCE),
             '--candidate-revision',REV,'--arm',arm]
        with (d/f'{arm}-driver.log').open('x') as log:
            status[arm]=subprocess.run(cmd,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT).returncode
        print(cohort,arm,status[arm],flush=True)
        write(d/'status.json',status)


def audit(cohort,profile,host):
    d=V/cohort;m,expected=workload(profile);status=read(d/'status.json')
    subprocess.run([sys.executable,str(V/'report.py'),cohort],check=True,stdout=subprocess.DEVNULL)
    assert set(status)==set(ORDER)
    data={};metrics={};failed={};common=None
    for arm in ORDER:
        p=d/arm
        seq=rows(p/'requests.jsonl') if (p/'requests.jsonl').exists() else []
        keys=('rid','round','stage','agent','prompt_sha256','prompt_tokens')
        assert [tuple(x[k] for k in keys) for x in seq]==expected[:len(seq)]
        assert all(x['finish_reason']=={'type':'length','length':32} and len(x['output_ids'])==32 for x in seq)
        if status[arm]:
            failed[arm]=dict(rc=status[arm],persisted_rows=len(seq));continue
        assert len(seq)==100
        c=read(p/'server-config.json');launch=read(p/'launch.json')
        assert launch['environment']['CUDA_VISIBLE_DEVICES']=='1'
        assert launch['source_commit']==(REV if arm in (H,G) else BASE)
        keys=('dtype','tp_size','pp_size','context_length','max_total_tokens','max_running_requests','page_size',
              'chunked_prefill_size','mem_fraction_static','disable_cuda_graph','disable_overlap_schedule','sampling_backend',
              'model_path','prefill_attention_backend','decode_attention_backend','random_seed')
        cfg={k:c[k] for k in keys};assert common is None or cfg==common;common=cfg
        assert c['context_length']==m['fixed_tokens']+96 and c['max_total_tokens']==3*c['context_length']
        assert c['max_running_requests']==32 and c['disable_cuda_graph'] and c['disable_overlap_schedule']
        assert bool(c['enable_hierarchical_cache'])==(arm!='gpu')
        if arm!='gpu':
            match=re.search(r'device size: (\d+), host size: (\d+)',(p/'server.log').read_text(errors='replace'))
            assert match and [int(x) for x in match.groups()]==[c['max_total_tokens'],(host*10**9)//131072]
            assert c['hicache_size']==host
        if arm in (H,G):
            assert c['verified_repeat_tokens']==63 and c['verified_repeat_gate']=='adaptive' and c['verified_repeat_refresh']
            assert bool(c.get('hmm_cache_model'))==(arm==H)
        state=read(p/'internal-after.json')[0];summ=read(p/'summary.json');s=summ['round_latency_s']
        entry=dict(wall_s=sum(s),round_s=s,mean_s=statistics.mean(s),sd_s=statistics.stdev(s),tokens_s=3200/sum(s),
                   matched_tokens=sum(x['cached_tokens'] for x in seq),verification=state.get('verified_decode_stats'),
                   graph_s=sum(x['graph_s'] for x in seq) if arm.startswith('kvflow') else 0)
        if entry['verification'] and entry['verification'].get('verified_batches'):
            ct=entry['verification'];b=ct['verified_batches'];n=ct['proposed_tokens']
            entry['mean_virtual_rows']=1+n/b
            entry['max_virtual_rows_at_least']=1+math.ceil(n/b)
        data[arm]=seq;metrics[arm]=entry
    comp={}
    for a,b in itertools.combinations(data,2):
        diff=[];n=0
        for x,y in zip(data[a],data[b],strict=True):
            ix=[j for j,(u,v) in enumerate(zip(x['output_ids'],y['output_ids'],strict=True)) if u!=v]
            n+=32-len(ix)
            if ix:diff.append(dict(rid=x['rid'],first_index=ix[0],different=len(ix)))
        comp[f'{a} vs {b}']=dict(exact=100-len(diff),matching_positions=n,differences=diff)
    out=dict(design=read(d/'design.json'),common_config=common,arms=metrics,failures=failed,parity=comp)
    if len(metrics)==4:
        out['speed_vs_gpu']={k:metrics['gpu']['wall_s']/v['wall_s'] for k,v in metrics.items()}
        out['speed_vs_kvflow']={k:metrics['kvflow']['wall_s']/v['wall_s'] for k,v in metrics.items()}
        out['same_decoder_hmm_over_graph']=metrics[G]['wall_s']/metrics[H]['wall_s']
    write(d/'independent-audit.json',out)
    return out


def render(cohort,profile,host,out):
    m=out['arms'];items=[];diff_lines=[]
    for arm in ORDER:
        if arm not in m:
            items.append(f'| {TITLE[arm]} | 未完成 | — | — | — | — |');continue
        v=m[arm];sp=out.get('speed_vs_kvflow',{}).get(arm);gp=out.get('speed_vs_gpu',{}).get(arm)
        a=f'{sp:.4f}×' if sp else '—'; b=f'{gp:.4f}×' if gp else '—'
        items.append(f"| {TITLE[arm]} | {v['wall_s']:.3f} | {v['mean_s']:.3f} ± {v['sd_s']:.3f} | {a} | {b} | {v['matched_tokens']:,} |")
    parity=out['parity'];exact=sum(p['exact']==100 for p in parity.values())
    for key,p in parity.items():
        if p['exact']<100:diff_lines.append(f"- {key}: {p['exact']}/100 条完整相同，{p['matching_positions']}/3200 个 token 位置一致。")
    counts=[]
    for k in (H,G):
        if k in m:
            s=m[k]['verification'] or {}
            counts.append(f"- {TITLE[k]}：lag/引用提议 {s.get('lag_proposals',0)}/{s.get('reference_proposals',0)}，完成 {s.get('verified_batches',0)} 个验证批，"
                          f"验过 {s.get('proposed_tokens',0)} 个提议 token，额外提交 {s.get('extra_tokens',0)} 个，临时 KV 槽不足回退 {s.get('no_free_slots',0)} 次。")
    contrast=out.get('same_decoder_hmm_over_graph')
    text=f"同一验证器下 HMM 相对原图的速度比为 **{contrast:.4f}×**。" if contrast else '部分运行未完成，保留其退出信息。'
    (V/cohort/'README.md').write_text(f"""# Figure 4 单分支 {profile.split('-')[1]}/32/32 联合交付版回放

在一张 RTX 4090 GPU1 上用 Llama-3.1-8B BF16 完整执行 {profile} 文件。每臂独立启动新进程，每个角色前缀预热两次，再执行源文件十轮、每轮十个串行阶段。每步生成 32 个 token，贪心采样。GPU KV 槽为 {out['design']['gpu_slots']}，层级缓存预算为 {host} 十进制 GB。真实 admission=32；两个验证臂使用冻结交付提交 c97fc50 和相同的 width=63、adaptive-refresh。原图和 GPU-only 分母均来自这次同卡、同文件的实际完整运行。论文 Figure 4 的模型与机器是 Qwen2.5-32B/H100，此实验补充相应数据形状。[条件与 SHA](design.json)

| 按执行顺序 | 十轮总时长，秒 | 工作流均值 ± 样本标准差，秒 | 相对普通 KVFlow | 相对 GPU-only | 缓存匹配 token |
| --- | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(items)}

{text} 相对普通原图的整体速度包含验证式解码的影响。每种配置只有一个独立进程，十轮标准差描述进程内的重复。计时包括图臂的应用图 HTTP 更新。[全量原始比较](report.json)

六种可能配对中实际完成 {len(parity)} 对；{exact} 对在全部 100 请求、3,200 个输出位置上严格相同。独立审计逐项核对原始输入数组、顺序、角色、停止原因、设备、容量和源码提交。[独立逐对校验](independent-audit.json)
{chr(10).join(diff_lines)}

{chr(10).join(counts)}

设定 63 是提议宽度上限。由于每个请求最多生成 32 个 token，prefill 已生成第一个 token，验证器保留一个目标模型的后继决策，因此该短输出形状不能用来证明一次执行了超过 32 行的验证前向。
""")


if __name__=='__main__':
    mode=sys.argv[1]
    for params in PROFILES:
        design(*params)
        if mode=='run':
            run(*params)
            try:render(*params,audit(*params))
            except Exception as exc:print('audit diagnostic:',repr(exc),flush=True)
        elif mode=='audit':render(*params,audit(*params))
        elif mode!='lock':raise ValueError(mode)
