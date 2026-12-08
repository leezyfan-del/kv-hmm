"""Audit identical HTTP inputs and actual scheduler prefill packing per wave."""
from pathlib import Path
import json
import re
from statistics import mean

P=Path(__file__).resolve().parent
arms=sorted(d for d in P.glob('0*-*') if (d/'client/summary.json').exists())
parents=[P.parent/'dag'/'01-kvflow',P.parent/'dag'/'04-kvflow']
def read(path,name):
    return list(map(json.loads,(path/'client'/name).read_text().splitlines()))
def load(path):
    rows=read(path,'requests.jsonl')
    waves=read(path,'waves.jsonl')
    cfg=json.loads((path/'client/server-config.json').read_text())
    summary=json.loads((path/'client/summary.json').read_text())
    batches=[(int(n),int(r)) for n,r in re.findall(r'Prefill batch. #new-seq: (\d+).*?#running-req: (\d+)',(path/'server.log').read_text())]
    last=[];n=0
    while n<len(rows):
        b=batches.pop(); last.append(b);n+=b[0]
    assert n==len(rows)
    last.reverse();shapes={}
    for wave in waves:
        pack=[];remain=wave['batch_size']
        while remain:
            b=last.pop(0);pack.append(b);remain-=b[0];assert remain>=0
        for rid in wave['requests']:shapes[rid]=pack
    return rows,summary,shapes,cfg

data={p.name if p in arms else f'dag/{p.name}':load(p) for p in parents+arms}
base_r,_,_,base_c=data['dag/01-kvflow']
frozen={k:base_c[k] for k in ['context_length','max_total_tokens','hicache_size','tensor_parallel_size','pp_size','attention_backend','dtype','prefill_attention_backend','decode_attention_backend','random_seed','max_running_requests'] if k in base_c}
metrics={}
for k,(rows,summary,shape,cfg) in data.items():
    assert all(cfg[x]==val for x,val in frozen.items())
    assert len(rows)==len(base_r)
    assert all(all(a[key]==b[key] for key in ('rid','wave','agent','stage','prompt_sha256','cached_tokens','finish_reason')) for a,b in zip(rows,base_r))
    metrics[k]={key:summary[key] for key in ('requests','req_s','output_tokens_s','ttft_p50_ms','ttft_p95_ms','e2e_p50_ms','e2e_p95_ms','step_ttft_p50_ms','step_ttft_p95_ms','cached_tokens','batched_prefills','prefills_alongside_running')}
def mismatch(left,right):
    a,_,su,_=data[left];b,_,sv,_=data[right]
    deltas=[]
    for row,other in zip(a,b):
        idx=[i for i,(x,y) in enumerate(zip(row['output_ids'],other['output_ids'],strict=True),1) if x!=y]
        if idx:
            rid=row['rid']
            deltas.append(dict(rid=rid,indices_one_based=idx,left_ids=row['output_ids'],right_ids=other['output_ids'],left_wave_prefills=su[rid],right_wave_prefills=sv[rid]))
    return dict(changed_sequences=len(deltas),changed_token_positions=sum(len(r['indices_one_based']) for r in deltas),differences=deltas)
comparisons={}
for left in data:
    for right in list(data)[list(data).index(left)+1:]:
        comparisons[f'{left} vs {right}']=mismatch(left,right)
d=dict(config=frozen,all_40_prompt_ids_fingerprint_and_cached_lengths_match=True,metrics=metrics,parity=comparisons)
if len(arms)==4:
    means={}
    for label, names in (('baseline',[f'dag/{p.name}' for p in parents]),('wait_on',[arms[0].name,arms[3].name]),('wait_off',[arms[1].name,arms[2].name])):
        means[label]={k:mean(metrics[name][k] for name in names) for k in metrics[names[0]]}
    d['two_run_means']=means
    d['reqs_per_second_ratio_on_over_off']=means['wait_on']['req_s']/means['wait_off']['req_s']
    d['reqs_per_second_ratio_on_over_original']=means['wait_on']['req_s']/means['baseline']['req_s']
(P/'comparison.json').write_text(json.dumps(d,indent=2)+'\n')
print(d.get('two_run_means',metrics))
