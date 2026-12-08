"""Fixed-Q microprobes on pristine graph KVFlow. Each trial starts with a flushed cache."""
from collections import defaultdict
import json
import re
from pathlib import Path
from types import SimpleNamespace

from run import HERE,FIG7,ROOT,Launcher,serving
from replay import client,load

def run():
    manifest,g=load()
    wave=[rows[2] for rows in g.values()]
    modes=[('one15',[r for r in wave if r['finqa_line']==15]),
           ('one19',[r for r in wave if r['finqa_line']==19]),('stage16',wave)]
    center=next(r for r in wave if r['finqa_line']==15)
    folder=HERE/'bf16-probe'
    folder.mkdir(exist_ok=False)
    args=SimpleNamespace(device='1',baseline=ROOT/'runtime/kvflow-ab-baseline',candidate=ROOT/'runtime/kvflow-hmm-confirmed')
    serving.subprocess=Launcher(['--decode-log-interval','1'],{})
    evidence=[]
    with serving.service(args,'kvflow',folder,manifest) as url,client() as h:
        for rep in range(2):
            for name,rows in modes:
                for cutoff in (0,344,353):
                    idx=len(evidence)
                    flush=h.post(url+'/flush_cache',timeout=60);flush.raise_for_status()
                    # Distinct handles prevent obsolete native tracking IDs surviving root reset.
                    role=f'numeric-{rep}-{name}-{cutoff}'
                    target=rows[0] if len(rows)==1 else center
                    if cutoff:
                        warm=target['input_ids'][:cutoff]+[120004]
                    else:
                        # Equal unrelated prime traffic in cold cases; BOS differs from true inputs.
                        warm=[1234]*344+[120004]
                    prime=h.post(url+'/generate',json=dict(input_ids=warm,agent_id=role,
                        sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True)),timeout=60)
                    prime.raise_for_status()
                    body=dict(agent_id=role,return_logprob=True,top_logprobs_num=5,
                         sampling_params=dict(temperature=0,max_new_tokens=6,ignore_eos=False))
                    if len(rows)==1:
                        body.update(input_ids=rows[0]['input_ids'],rid=f'numeric-{idx}-{rows[0]["rid"]}')
                    else:
                        body.update(input_ids=[r['input_ids'] for r in rows],rid=[f'numeric-{idx}-{r["rid"]}' for r in rows])
                    log=folder/'server.log'
                    start=log.stat().st_size
                    result=h.post(url+'/generate',json=body,timeout=120)
                    result.raise_for_status()
                    reply=result.json()
                    if len(rows)==1:reply=[reply]
                    assert len(reply)==len(rows)
                    with log.open('rb') as f:
                        f.seek(start)
                        text=f.read().decode(errors='replace')
                    shapes=re.findall(r'Prefill batch\. #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',text)
                    dec=list(map(int,re.findall(r'Decode batch\. #running-req: (\d+)',text)))
                    observed=[]
                    for r,data in zip(rows,reply,strict=True):
                        m=data['meta_info']; ids=data['output_ids']; top=m['output_top_logprobs']
                        assert m['id']==f'numeric-{idx}-{r["rid"]}' and 1<=len(ids)<=6 and len(top)==len(ids)
                        observed.append(dict(rid=r['rid'],output_ids=ids,finish_reason=m['finish_reason'],
                            cached_tokens=m['cached_tokens'],top5=[[(v[1],v[0]) for v in vals] for vals in top]))
                    evidence.append(dict(repeat=rep,mode=name,primed_rid=target['rid'],primed_prefix_length=cutoff,
                                    prefills=shapes,decode_batch_sizes=dec,rows=observed))
                    serving.write(folder/'observations.json',evidence)
    # Catalogue reproducible changes with a single controlled variable.
    by=defaultdict(list)
    for z in evidence:
        for row in z['rows']:
            by[(z['mode'],z['primed_prefix_length'],row['rid'])].append(row)
    pairs=[]
    for (mode,n,rid),v in by.items():
        for (mode2,n2,rid2),w in by.items():
            if rid!=rid2 or (mode,n)>=(mode2,n2) or not ((mode==mode2)^(n==n2)):continue
            if len(v)!=2 or len(w)!=2:continue
            left,right=v[0],w[0]
            if any(x['output_ids']!=left['output_ids'] for x in v) or any(x['output_ids']!=right['output_ids'] for x in w):continue
            if left['output_ids']==right['output_ids']:continue
            t=next((i for i,(x,y) in enumerate(zip(left['output_ids'],right['output_ids'])) if x!=y),
                    min(len(left['output_ids']),len(right['output_ids'])))
            pairs.append(dict(rid=rid,conditions=[[mode,n],[mode2,n2]],actual_cached=[left['cached_tokens'],right['cached_tokens']],
                       first_difference_0based=t,outputs=[left['output_ids'],right['output_ids']],
                       top5_at_first_difference=[left['top5'][t] if t<len(left['top5']) else [],
                                                right['top5'][t] if t<len(right['top5']) else []]))
    serving.write(folder/'reproducible.json',dict(byte_identical_inputs=True,source='pristine BF16 KVFlow, greedy, max 6 diagnostic tokens, real role text',
                                         each_condition_repeated_twice=True,differences=pairs))
    print('Reproducible pairwise changes:',len(pairs))

if __name__=='__main__':run()
