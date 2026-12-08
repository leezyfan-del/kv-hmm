"""Summarize the actual shared-BF16-kernel tests without assigning a cause to original logits."""
from pathlib import Path
import json

import audit
from audit import HERE,BASE,load


def report(folder):
    d=json.loads((folder/'intervention.json').read_text())
    results={};paths={}
    for k,cond in d['conditions'].items():
        paths[k]=load(folder/k)
        # Same application input alone does not guarantee preservation of the original BF16 results.
        orig=load(BASE/k.split('-')[1])
        results[k]=dict(makespan_s=cond['group_makespan_s'],http_peak=cond['concurrent_inflight_http_peak'],
            gpu_decode_peak=cond['max_observed_decode_batch'],cached=cond['cached_tokens'],tokens=cond['output_tokens'],
            exact_original_same_policy=sum(orig[r]['output_ids']==x['output_ids'] and orig[r]['finish_reason']==x['finish_reason'] for r,x in paths[k].items()))
    probe={}
    for cond in ('stock-kvflow','fixed-kvflow'):
        path=folder/cond/'prefill-probe.json'
        if not path.exists():continue
        a=json.loads(path.read_text());data={}
        for r in a['records']:
            key=f"{r['requested_cut']}/{r['request_count']}"
            data.setdefault(key,[]).append(dict(cached=r['actual_cached'],batch=r['logged_prefill_batches'],
                top=r['chosen'],margin=r['top_two_margin'],logprobs=r['top5_token_logprob']))
        probe[cond]=data
    focus={}
    for cond,rows in paths.items():
        r=rows['peer128-104-planning']
        focus[cond]=dict(chosen_first=r['output_ids'][0],cached=r['cached_tokens'],complete_ids=r['output_ids'])
    meta=dict(arms=results,pairing={k:dict(full_outputs_and_stops=v['full_outputs_and_stops'],roles=v['roles'],strata=v['strata']) for k,v in d['pairs'].items()},probe=probe,focus=focus)
    if all(k in paths for k in ('fixed-hmm','fixed-kvflow','stock-hmm','stock-kvflow')):
        cells={}
        for rid in paths['fixed-hmm']:
            equal=[]
            for method in ('stock','fixed'):
                g,h=paths[method+'-kvflow'][rid],paths[method+'-hmm'][rid]
                equal.append(g['output_ids']==h['output_ids'] and g['finish_reason']==h['finish_reason'])
            key='stock_'+('same' if equal[0] else 'different')+'__fixed_'+('same' if equal[1] else 'different')
            cells[key]=cells.get(key,0)+1
        meta['policy_parity_cross_tab']=cells
    (folder/'metrics.json').write_text(json.dumps(meta,indent=2)+'\n')
    return meta


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);meta=report(p.parse_args().folder)
    for k,v in meta['arms'].items():print(k,v)
    for p,v in meta['pairing'].items(): print(p,v['full_outputs_and_stops'])
    for c,v in meta['probe'].items():
        print(c,{k:[(x['top'],x['cached'],x['batch'],x['margin']) for x in vs] for k,vs in v.items()})
