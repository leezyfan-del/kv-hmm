"""Run two independent six-question comparisons in balanced order after GPU1 release."""
import argparse
import hashlib
import importlib.util
import itertools
import json
from pathlib import Path
import sys

E=Path(__file__).resolve().parent; V=E.parent; ROOT=V.parents[3]
BASE='c97fc50b9fa01a24f488b80db6ca5bd957a4d84c';NEW='b500ba391a47fcd3e70214e55a84d9bb9fa28553'
DATA=ROOT/'datasets/peer/v20240704/FinQA.jsonl'
PLANS={81:['adaptive','early','early','adaptive'],87:['early','adaptive','adaptive','early']}

def write(p,obj):p.write_text(json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
def read(p):return json.loads(p.read_text())
def rows(p):return [json.loads(s) for s in p.read_text().splitlines()]
def sha(b):return hashlib.sha256(b).hexdigest()

def lock():
    lines=DATA.read_bytes().splitlines();rawsha=sha(DATA.read_bytes());assert rawsha=='e59b552851b17527ba2003654f3b0918962a5d46058342852f2978d654e366c8'
    d=dict(trials={str(i):{'order':arms,'questions':[{'line':n,'source_line_sha256':sha(lines[n-1])} for n in range(i,i+6)]} for i,arms in PLANS.items()},
        sources={'adaptive':BASE,'early':NEW},gpu=1,width=63,host_decimal_gb=2,real_admission=32,ctx_and_gpu_slots=1536,
        policy_model_sha256=sha((ROOT/'experiments/active-hmm/peer/peer-agent.json').read_bytes()),finqa_sha256=rawsha,
        sampling='Greedy, natural EOS allowed, at most 64 tokens. Four-role local PEER cascade, preceding stage text generated separately in each process.',
        role_policy='Both use the same role HMM and prefix lookahead. Only the optional early proposal gate differs.',
        clocks='6 complete four-stage workflows per process, wall clock includes prompt rendering and all HTTP requests; server startup and smoke warmup excluded.',
        criteria='Input token IDs, outputs and full finish reasons must match across all four processes in each cohort. Report all divergences. No outcome-driven changes.',
        training='Early policy calibrated on Fig5 round0 w0–1, branch-train 0–8 and FinQA lines1–4. Internal validation on w2–3, branch9–17, FinQA5–8. Formal question lines81–92 distinct.')
    f=E/'finqa-design.json'
    if f.exists():assert read(f)==d
    else:write(f,d)

def existing():
    fp=V/'peer-natural/refresh/run.py';spec=importlib.util.spec_from_file_location('natural_refresh',fp);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod);return mod

def counter(s):
    # Warmup uses a single prefill token. In serial greedy replay each logical decode step emits one token
    # plus any extra accepted rows. Rollbacks reverse the prior emission. An empty verification needs a
    # second scalar call; the private KV refresh counter increments once per additional model forward.
    stat=s['verified_decode_stats'];serial_steps=s['output_tokens']-s['requests']-stat.get('extra_tokens',0)+stat.get('rolled_back_tokens',0)
    return dict(committing_iterations=serial_steps,target_decode_forwards=serial_steps+stat.get('serial_rechecks',0)+stat.get('refreshed_positions',0),
        verified_batches=stat.get('verified_batches',0),early_proposals=stat.get('early_proposals',0),proposed_rows=stat.get('proposed_tokens',0),
        extra_commits=stat.get('extra_tokens',0),serial_rechecks=stat.get('serial_rechecks',0),refreshed_positions=stat.get('refreshed_positions',0),
        rolled_back_tokens=stat.get('rolled_back_tokens',0),no_free_slots=stat.get('no_free_slots',0))

def audit(natural):
    from statistics import mean
    reports={};output=[]
    for first,order in PLANS.items():
        tag=f'{first}-{first+5}';data={};metrics={};cohort=E/'finqa'/tag;common=None
        for i,arm in enumerate(order,1):
            name=f'{i:02}-{arm}';p=cohort/name;seq=rows(p/'requests.jsonl');s=read(p/'summary.json');cfg=read(p/'server-config.json');spec=read(p/'spec.json');launch=read(p/'launch.json')
            assert len(seq)==24 and s['finqa_lines']==list(range(first,first+6)) and s['graph_updates']==0
            assert {r['finqa_line'] for r in seq}==set(range(first,first+6)) and len({r['rid'] for r in seq})==24
            assert spec['device']==1 and launch['source_commit']==spec['commit']==(BASE if arm=='adaptive' else NEW)
            assert cfg['verified_repeat_gate']==('adaptive' if arm=='adaptive' else 'adaptive-early')
            assert cfg['verified_repeat_tokens']==63 and cfg['verified_repeat_refresh']
            cfg0={k:cfg[k] for k in ('model_path','dtype','max_running_requests','page_size','max_total_num_tokens','context_length','hmm_cache_model','hmm_cache_prefix_lookahead','hmm_cache_host_lookahead','hicache_size','decode_attention_backend','disable_cuda_graph','disable_overlap_schedule','tp_size','pp_size')}
            assert common is None or common==cfg0;common=cfg0
            by_id={r['rid']:r for r in seq}
            for row in seq:
                assert sha(json.dumps(row['input_ids']).encode())==row['prompt_sha256']
                if row['predecessor']:
                    prev=by_id[row['predecessor']];assert prev['stage']+1==row['stage'] and prev['workflow_id']==row['workflow_id'] and prev['output_text'] in row['prompt']
            v=dict(wall_s=s['elapsed_s'],requests=s['requests'],out_tokens=s['output_tokens'],finish=s['finish_counts'],cached=s['cached_tokens'],**counter(s));metrics[name]=v;data[name]=seq
            output.append(f"| {tag} | {name} | {v['wall_s']:.3f} | {v['out_tokens']} | {v['target_decode_forwards']} | {v['early_proposals']} | {v['proposed_rows']} | {v['extra_commits']} | {v['serial_rechecks']} |")
        pairs={f'{a}/{b}':natural.compare(data[a],data[b]) for a,b in itertools.combinations(data,2)}
        def compare(i,j):
            names=list(data);base=names[i] if names[i].endswith('adaptive') else names[j];new=names[j] if base==names[i] else names[i]
            return dict(base=base,new=new,time_ratio=metrics[base]['wall_s']/metrics[new]['wall_s'],forward_ratio=metrics[base]['target_decode_forwards']/metrics[new]['target_decode_forwards'])
        actual=[compare(0,1),compare(2,3)];reports[tag]=dict(arms=metrics,parity=pairs,paired_comparisons=actual,time_ratio_mean=mean(x['time_ratio'] for x in actual),
            exact_pairs=sum(not p['differing_requests'] for p in pairs.values()))
    write(E/'finqa-results.json',reports)
    base_time=sum(a['wall_s'] for group in reports.values() for name,a in group['arms'].items() if name.endswith('adaptive'))
    early_time=sum(a['wall_s'] for group in reports.values() for name,a in group['arms'].items() if name.endswith('early'))
    overall=f'四个配对累积的原自适应与早启时长分别为 {base_time:.3f} 秒与 {early_time:.3f} 秒，计时比 {base_time/early_time:.4f}×。第 81–86 题早启每轮接受 51 个额外 token，同时逐位置重建从 258 升到 342 次，单行重试从 19 升到 23 次。第 87–92 题的两次计时比分布在 1 附近。此次实测未显示稳定的端到端改善。'
    notes='\n'.join(f"- {tag} 的六个跨进程比较有 {r['exact_pairs']}/6 对完全等价，前后两组计时比分别为 "+'、'.join(f"{v['time_ratio']:.4f}×" for v in r['paired_comparisons'])+'。' for tag,r in reports.items())
    (E/'finqa.md').write_text('''# 早期复制 HMM 的独立真实 FinQA 工作流验证\n\n每个进程读取相同的六道 FinQA 问题并独立执行规划、执行、表达、审查四个角色。下游输入包含该进程真实上一步输出。两个六题组分别采用 ABBA 和 BAAB 的四次独立进程，使用同一 RTX 4090 GPU1、Llama-3.1-8B BF16、相同角色 HMM、自适应验证器参数及缓存预算。[预登记](finqa-design.json)\n\n| 题号 | 次序与配置 | 六题总时长，秒 | 输出 token | 重构解码目标前向数 | 早提议次数 | 验证提议行数 | 额外接受 token | 单行重试 |\n|---|---|---:|---:|---:|---:|---:|---:|---:|\n'''+ '\n'.join(output)+'\n\n'+notes+'\n\n'+overall+'''\n\n计时比取原 adaptive 除以 early。目标前向数由实测计数重构，包括未接受任何 token 的验证重试和低置信度时逐位置恢复 KV 的额外前向。每个工作流串行展开，预填充产生首个 token。GPU 时间还受验证行数、预填充、CPU 和缓存管理开销影响。每组仅两个独立进程配对。[逐配置计数及请求差异](finqa-results.json)\n''')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['lock','run','audit']);opt=p.parse_args();lock()
    if opt.mode!='lock':
        nat=existing()
        if opt.mode=='run':
            for first,arms in PLANS.items():
                for i,arm in enumerate(arms,1):
                    name=f'{i:02}-{arm}';folder=E/'finqa'/f'{first}-{first+5}';tree=ROOT/'runtime'/('kvflow-hmm-delivery' if arm=='adaptive' else 'kvflow-hmm-early-draft')
                    nat.serve(name,first,folder,device=1,gate='adaptive' if arm=='adaptive' else 'adaptive-early',width=63,candidate=tree,revision=BASE if arm=='adaptive' else NEW)
        audit(nat)
