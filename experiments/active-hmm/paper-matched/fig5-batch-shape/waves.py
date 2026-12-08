"""Same-source control with deterministic four-owner arrival groups via native batch submission."""
import json
import os
from pathlib import Path
import re
import sys
import time
from collections import Counter
from argparse import ArgumentParser
import run as main

HERE=Path(__file__).resolve().parent
fig=main.fig


def replay(url,label,flows,ri,out):
    prefix='calibration' if ri==0 else 'heldout'
    graph=fig.CurrentGraph(url,flows,label=='graph-b4')
    elapsed=time.perf_counter
    data=[]
    begin=elapsed()
    with fig.client() as http,(out/f'{prefix}-{ri}-requests.jsonl').open('x',buffering=1) as stream:
        graph.update(http,0,0)
        for stage in range(10):
            if stage:
                for lane in range(4):graph.update(http,lane,stage)
            roles=[];owners=[];rids=[];prompts=[]
            for flow in flows:
                step=flow['runs'][ri][stage]
                role=step['agent'];wid=f"fig5-{prefix}-w{flow['workflow']}-r{ri}"
                roles.append(role);owners.append(wid);rids.append(f'{wid}-s{stage}')
                prompts.append(flow['agents'][role]+step['suffix'])
            payload=dict(rid=rids,agent_id=roles,workflow_id=owners,input_ids=prompts,stream=False,
                         sampling_params=dict(temperature=0,max_new_tokens=256,ignore_eos=True))
            post=elapsed()
            res=http.post(url+'/generate',json=payload,timeout=200);res.raise_for_status()
            response=res.json()
            assert isinstance(response,list) and len(response)==4
            for lane,item in enumerate(response):
                meta=item['meta_info'];assert meta['id']==rids[lane]
                assert meta['completion_tokens']==len(item['output_ids'])==256
                assert meta['prompt_tokens']==len(prompts[lane])==1280 and meta['finish_reason']['type']=='length'
                row=dict(rid=rids[lane],workflow=flows[lane]['workflow'],round_id=ri,stage=stage,agent=roles[lane],owner=owners[lane],
                         prompt_sha256=fig.digest(prompts[lane]),input_tokens=1280,cached_tokens=meta['cached_tokens'],
                         finish_reason=meta['finish_reason'],output_ids=item['output_ids'],
                         group_sent_s=post-begin,group_reply_s=elapsed()-begin)
                stream.write(json.dumps(row)+'\n');data.append(row)
        for lane in range(4):graph.update(http,lane,10)
    return dict(elapsed_s=elapsed()-begin,graph_calls=graph.tick,graph_http_s=sum(graph.times),
                calls=40,native_multi_generate_posts=10,lanes_per_post=4,cached_tokens=sum(v['cached_tokens'] for v in data))


def measure(label,device,flows,out):
    path=out/label;path.mkdir()
    with main.service(label,path,device) as url:
        with fig.client() as http:
            for flow in flows:
                for role,prefix in flow['agents'].items():
                    for repeat in range(2):fig.generate(http,url,prefix,role,1,f'warm-{role}-{repeat}')
        cal=replay(url,label,flows,0,path)
        with (path/'server.log').open('rb') as log:
            log.seek(0,2)
            m=replay(url,label,flows,1,path)
            native=log.read().decode(errors='replace')
        pf=Counter(tuple(map(int,row)) for row in main.LOG_PREFILL.findall(native))
        dec=Counter((int(n),v) for n,v in main.LOG_DECODE.findall(native))
        m['native_prefill']={str(k):v for k,v in pf.items()}
        m['sampled_decode']={str(k):v for k,v in dec.items()}
        m['matched_layout']=(pf=={(1,256,1024):40} and max((n for n,_ in dec),default=0)==4
                             and all(v=='True' for _,v in dec))
        fig.write_json(path/'summary.json',dict(calibration=cal,heldout=m))
    print(label,m,flush=True)


def compare(out):
    labels=['graph-b4','hmm-b4']
    dirs=[out/n for n in labels]
    a,b=({r['rid']:r for r in main.rows(d/'heldout-1-requests.jsonl')} for d in dirs)
    assert len(a)==40 and set(a)==set(b)
    changed=[];eq=0;old={}
    for rid,x in a.items():
        y=b[rid];assert all(x[k]==y[k] for k in ('agent','owner','stage','workflow','prompt_sha256','input_tokens','finish_reason'))
        pairs=list(zip(x['output_ids'],y['output_ids'],strict=True))
        eq+=sum(j==k for j,k in pairs)
        if x['output_ids']!=y['output_ids']:
            changed.append(dict(rid=rid,first_different_token=next(i for i,(j,k) in enumerate(pairs,1) if j!=k)))
    for label,current in zip(labels,[a,b],strict=True):
        asyn={r['rid']:r for r in main.rows(HERE/'three-arm'/label/'heldout-1-requests.jsonl')}
        old[label]=sum(asyn[rid]['output_ids']==r['output_ids'] for rid,r in current.items())
    m=[main.read(d/'summary.json')['heldout'] for d in dirs]
    result=dict(identical_output_requests=40-len(changed),identical_token_positions=eq,positions=10240,
                changed=changed,reference_over_hmm=m[0]['elapsed_s']/m[1]['elapsed_s'],
                graph_layout=m[0]['matched_layout'],hmm_layout=m[1]['matched_layout'],same_policy_asynchronous_exact_sequences=old)
    fig.write_json(out/'comparison.json',result);print(result,flush=True)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--device',type=int,default=0);p.add_argument('--out',type=Path,default=HERE/'fixed-arrival');args=p.parse_args()
    flows,contract=main.input_contract()
    args.out.mkdir(exist_ok=False)
    # Tokenizer sends BLOCK, then four normalized requests in caller lane order, then UNBLOCK.
    os.environ['SGLANG_ENABLE_COLOCATED_BATCH_GEN']='1'
    fig.write_json(args.out/'design.json',dict(input=contract['trace_sha256'],stage_sync=True,blocker=True,
                  transport='one native four-request /generate HTTP batch per fixed stage, independent rids, agents, workflow_ids',
                  common_scheduler_commit=contract['graph_and_hmm_share_frozen_scheduler_commit'],
                  warmup='same 2 fixed-prefix requests per role, then full 40-request calibration',round=1))
    for label in ['graph-b4','hmm-b4']:measure(label,args.device,flows,args.out)
    compare(args.out)
