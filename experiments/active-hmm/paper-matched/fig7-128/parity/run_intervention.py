"""Same-GPU, BF16, 128-lane fixed versus stock dense projections on both cache policies."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

HERE=Path(__file__).resolve().parent
FIG=HERE.parent
sys.path.insert(0,str(FIG))
spec=importlib.util.spec_from_file_location("fig7_128_service",FIG/"run.py")
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
from workload import assets,tokenizer,read_frozen,run_lanes,client,dump,digest
from audit import compare,load

TRAINED=FIG/'runs/agent-hmm.json'
CAPTURE=FIG/'runs/captured-inputs.jsonl'
TML=FIG.parent/'peer-parity/bf16-cpu'
STOCK=dict(graph=base.BASE,hmm=base.HMM)
ORIGINAL=dict(base.REVS)
TARGET='peer128-104-planning'
COMPANION='peer128-001-executing'


def checkout(kernel):
    staged=json.loads((TML/'staged.json').read_text())
    if kernel=='stock':
        base.BASE,base.HMM,base.REVS=STOCK['graph'],STOCK['hmm'],ORIGINAL.copy()
        return
    base.BASE,base.HMM=(TML/'worktrees'/arm for arm in ('graph','hmm'))
    base.REVS={path:staged[arm]['staged'] for path,arm in [(base.BASE,'graph'),(base.HMM,'hmm')]}
    assert staged['graph']['changes']==staged['hmm']['changes']
    for arm,path in [('graph',base.BASE),('hmm',base.HMM)]:
        assert all(digest((path/f).read_bytes())==h for f,h in staged[arm]['changes'].items())
        assert digest((path/'python/sglang/srt/layers/_peer_tml_ops.py').read_bytes())=='dec3895a6d8ebdde31a1007f68d8f6fa562f3af2f96fee94c647075078811ddb'


def trials(url,folder,frozen):
    rows={row['rid']:row for seq in frozen.values() for row in seq}
    target,other=rows[TARGET],rows[COMPANION]
    observations=[]
    log=folder/'server.log'
    with client() as http:
        for repeat in range(2):
            for cutoff in (344,345):
                for size in (1,2):
                    role=f'probe-{repeat}-{cutoff}-{size}'
                    r=http.post(url+'/flush_cache',timeout=20);r.raise_for_status()
                    assert target['input_ids'][cutoff]!=120004
                    r=http.post(url+'/generate',json=dict(rid=role+'-prime',agent_id=role,
                        input_ids=target['input_ids'][:cutoff]+[120004],
                        sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=60)
                    r.raise_for_status()
                    seq=[target,other][:size]
                    ids=[x['input_ids'] for x in seq]
                    names=[role+'-'+x['rid'] for x in seq]
                    body=dict(input_ids=ids[0] if size==1 else ids,rid=names[0] if size==1 else names,agent_id=role,
                              sampling_params=dict(max_new_tokens=1,temperature=0,ignore_eos=False),
                              return_logprob=True,top_logprobs_num=5)
                    start=log.stat().st_size
                    r=http.post(url+'/generate',json=body,timeout=60);r.raise_for_status()
                    replies=[r.json()] if size==1 else r.json()
                    assert [x['meta_info']['id'] for x in replies]==names
                    m=replies[0]['meta_info'];top=m['output_top_logprobs'][0]
                    observed=sorted(((int(t[1]),float(t[0])) for t in top),key=lambda z:-z[1])
                    with log.open('rb') as f:f.seek(start);text=f.read().decode(errors='replace')
                    shapes=re.findall(r'Prefill batch. #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)',text)
                    observations.append(dict(repeat=repeat,requested_cut=cutoff,actual_cached=m['cached_tokens'],
                        request_count=size,logged_prefill_batches=shapes,chosen=replies[0]['output_ids'][0],
                        top5_token_logprob=observed,top_two_margin=observed[0][1]-observed[1][1]))
                    dump(folder/'prefill-probe.json',dict(target=TARGET,companion=COMPANION,records=observations))


def main(args):
    cohort,_,templates,_=assets()
    tok=tokenizer()
    groups,trace=read_frozen(CAPTURE,cohort,templates,tok)
    m=json.loads((FIG/'runs/capture-manifest.json').read_text())
    assert trace==m['immutable_trace_sha256'] and digest(TRAINED.read_bytes())==m['role_model_sha256']
    args.out.mkdir(parents=True,exist_ok=True)
    for condition in args.order:
        kernel,arm=condition.split('-');checkout(kernel)
        folder=args.out/condition
        folder.mkdir(exist_ok=False)
        with base.service(args.device,arm,folder,TRAINED) as url:
            log=folder/'server.log';start=log.stat().st_size
            rows,summary=run_lanes(url,cohort,templates,tok,arm,groups)
            with log.open('rb') as f:
                startup=f.read(start).decode(errors='replace');measured=f.read().decode(errors='replace')
            alloc='\n'.join(x for x in startup.splitlines() if 'KV Cache is allocated' in x or 'host size:' in x)
            summary.update(reference_trace_sha256=trace,kernel=kernel,target_role_model_sha256=m['role_model_sha256'])
            base.write_run(folder,rows,summary,alloc+'\n'+measured)
            assert summary['concurrent_inflight_http_peak']==128
            if arm=='kvflow' and not args.skip_probes:
                trials(url,folder,groups)
        print(condition,summary['group_makespan_s'],summary['max_observed_decode_batch'],flush=True)
        summarize(args.out)


def summarize(out):
    conditions={}
    folders=sorted(p for p in out.iterdir() if (p/'summary.json').is_file())
    for path in folders:
        conditions[path.name]=json.loads((path/'summary.json').read_text())
    pairs={}
    for a,b in [('stock-kvflow','stock-hmm'),('fixed-kvflow','fixed-hmm'),('stock-kvflow','fixed-kvflow'),('stock-hmm','fixed-hmm')]:
        if a not in conditions or b not in conditions:continue
        pairs[a+'/'+b]=compare(load(out/a),load(out/b))
        assert conditions[a]['reference_trace_sha256']==conditions[b]['reference_trace_sha256']
        assert conditions[a]['device_host_token_pairs']==conditions[b]['device_host_token_pairs']
        assert pairs[a+'/'+b]['strata'].get('input_changed__cache_same',0)==0 and pairs[a+'/'+b]['strata'].get('input_changed__cache_different',0)==0
    dump(out/'intervention.json',dict(conditions=conditions,pairs=pairs))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',required=True)
    parser.add_argument('--out',type=Path,default=HERE/'runs')
    parser.add_argument('--order',nargs='+',default=['fixed-kvflow','fixed-hmm','stock-hmm','stock-kvflow'],
                        choices=[f'{k}-{a}' for k in ('stock','fixed') for a in ('kvflow','hmm')])
    parser.add_argument('--skip-probes',action='store_true')
    main(parser.parse_args())
