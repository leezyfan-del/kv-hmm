"""Train an early copy-mode prior on calibration owners, then replay unseen owners."""
from collections import Counter, defaultdict
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
V = HERE.parent
PAPER = V.parent
ROOT = PAPER.parents[2]
sys.path.insert(0, str(ROOT / 'runtime/kvflow-hmm-delivery/python/sglang/srt'))
sys.path.insert(0, str(ROOT / 'scripts'))
from hmm_shadow.lag_draft import LagDraft
from hmm_shadow.reference_draft import ReferenceDraft
from bench_active_hmm import make_workload


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def inputs():
    branch = PAPER.parent/'train/client/requests.jsonl'
    peer = PAPER.parent/'peer/train/client/requests.jsonl'
    fig = PAPER/'fig5/01-gpu/calibration-0-requests.jsonl'
    prompts = ROOT/'datasets/synthetic/fig5-llama-1024-c64.jsonl.gz'
    with gzip.open(prompts, 'rt') as f:
        flows = [json.loads(line) for line in f]
    _, _, calls = make_workload('branch', 'train', 18)
    branch_inputs = {(owner,stage):prompt for owner,steps in calls for stage,role,prompt in steps}
    data = []
    for path in (fig,branch,peer):
        for row in rows(path):
            if path == fig:
                assert row['round_id'] == 0 and len(row['output_ids']) == 256
                owner = row['workflow']; flow = flows[owner]
                step = flow['runs'][0][row['stage']]; prompt = flow['agents'][step['agent']] + step['suffix']
                assert hashlib.sha256(json.dumps(prompt,separators=(',',':')).encode()).hexdigest() == row['prompt_sha256']
                group,train = 'fig5-calibration',owner < 2
            elif path == branch:
                owner = row['workflow_id']; prompt = branch_inputs[owner,row['stage']]
                assert hashlib.sha256(json.dumps(prompt).encode()).hexdigest() == row['prompt_sha256']
                group,train = 'branch-train',int(owner.rsplit('-',1)[1]) < 9
            else:
                owner = row['finqa_line']; prompt = row['input_ids']
                assert 1 <= owner <= 8
                group,train = 'finqa-train',owner <= 4
            data.append((group,train,str(owner),prompt,row['output_ids'][:32]))
    hashes = {str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest()
              for path in (fig,branch,peer,prompts)}
    return data,hashes


def early_options(prompt, seen, width):
    # Copy sources are entirely request-local. Shortest matching suffix is a unigram.
    out = {'lag1':[seen[-1]]*width}
    if len(seen)>1 and seen[-2] != seen[-1]: out['lag2'] = (seen[-2:]*width)[:width]
    t = prompt[-8192:]+seen; end=len(t)-1; best=-1; bestlen=0
    for i in range(end-1,-1,-1):
        if t[i]!=t[end]: continue
        n=1
        while n < min(32,i+1) and t[i-n]==t[end-n]:n+=1
        if n>bestlen:best,bestlen=i,n
        if bestlen==32:break
    if best>=0:
        distance=end-best
        out['ref']=[t[best+1+j%distance] for j in range(width)]
    return out


def compile_row(group,train,owner,prompt,out):
    # Only the scoring harness sees the true future. Both selectors receive the local prefix.
    lag=LagDraft(128256);ref=ReferenceDraft(prompt)
    base={};opt={};contexts={}
    for pos in range(1,len(out)):
        seen=out[:pos];w=min(63,len(out)-pos-1);lag.update(seen);ref.update(seen)
        d=lag.block(w)
        if not d and w and ref.repetitive>=0.80:d=ref.block(w)
        base[pos]=d
        if pos<=2 and w:
            opt[pos]=early_options(prompt,seen,w)
            # Numeric token identities, role and workflow ID do not enter the prior.
            contexts[pos]=(len(set(prompt[-100:]))>90,seen[0] in prompt)
    return dict(group=group,train=train,owner=owner,out=out,base=base,opt=opt,contexts=contexts)


P_MATCH=.95; B_MATCH=.10

def fit(data):
    counts=defaultdict(Counter)
    for r in data:
        if not r['train']:continue
        for pos,sources in r['opt'].items():
            for mode,draft in sources.items():
                # A source can first appear at position 2 (e.g. lag2 or reference). Count its initial state once.
                if pos>1 and mode in r['opt'].get(1,{}):continue
                key=(mode,pos,*r['contexts'][pos]); c=counts[key];c['obs']+=1;c['match']+=draft[0]==r['out'][pos]
    return {k:min(.99,max(.01,((v['match']+3*.15)/(v['obs']+3)-B_MATCH)/(P_MATCH-B_MATCH))) for k,v in counts.items()}


def score_modes(r,priors):
    q={};prev={};options={}
    for pos,sources in r['opt'].items():
        scores={}
        for mode,draft in sources.items():
            if mode not in prev:
                h=priors.get((mode,pos,*r['contexts'][pos]),.05)
            else:
                match=r['out'][pos-1]==prev[mode]
                a=q[mode]*(P_MATCH if match else 1-P_MATCH);b=(1-q[mode])*(B_MATCH if match else 1-B_MATCH)
                h=.94*a/(a+b)+.04*b/(a+b)
            q[mode]=h;scores[mode]=h*P_MATCH+(1-h)*B_MATCH
        prev={k:v[0] for k,v in sources.items()}
        options[pos]=scores
    return options


def matched(out,pos,draft):
    for i,w in enumerate(draft):
        if w!=out[pos+i]:return i
    return len(draft)


def replay(r,threshold,width,oracle=False):
    out=r['out'];base=r['base'];opt=r['opt'];scores=r['scores']
    @lru_cache(None)
    def advance(pos):
        if pos>=len(out):return (0,0,0,0,0)
        d=base[pos];choices=[(d,False)]
        if pos in opt and not d:
            if oracle: choices += [(v,True) for v in opt[pos].values()]
            elif scores[pos]:
                top=max(scores[pos],key=scores[pos].get)
                if scores[pos][top]>=threshold:choices=[(opt[pos][top][:width],True)]
        alt=[]
        for draft,extra in choices:
            m=matched(out,pos,draft);f=advance(pos+m+1)
            alt.append((1+f[0],len(draft)+f[1],int(extra)+f[2],int(extra and m>0)+f[3],(m if extra else 0)+f[4]))
        return min(alt)
    return advance(1) if len(out)>1 else (0,0,0,0,0)


def aggregate(data,thresh,width,oracle=False):
    vals=[replay(r,thresh,width,oracle) for r in data]
    return dict(zip(('target_calls','proposed_rows','early_attempts','early_nonzero','early_matched'),map(sum,zip(*vals))))


def main():
    raw,hashes=inputs();data=[compile_row(*x) for x in raw];priors=fit(data)
    for row in data:row['scores']=score_modes(row,priors)
    train=[r for r in data if r['train']];test=[r for r in data if not r['train']]
    # Freeze after calibration loss. This penalizes every extra virtual row, including rejected ones.
    settings=[(th,w) for th in (.10,.15,.20,.25,.35,.50,.65,1.01) for w in (1,2,4,8,16,30)]
    def loss(param):
        a=aggregate(train,*param);return (a['target_calls']+.04*a['proposed_rows'],a['proposed_rows'])
    chosen=min(settings,key=loss);result={}
    for fold,rs in [('train',train),('heldout',test)]:
        all_groups={g:[r for r in rs if r['group']==g] for g in sorted({r['group'] for r in rs})}
        all_groups['all']=rs
        for g,x in all_groups.items():
            base=aggregate(x,1.01,1);early=aggregate(x,*chosen);ora=aggregate(x,1.01,1,True)
            result[f'{fold}/{g}']=dict(requests=len(x),owners=len({(r['group'],r['owner']) for r in x}),
                output_positions=sum(len(r['out']) for r in x),base=base,early=early,oracle=ora,
                target_call_ratio=base['target_calls']/early['target_calls'],
                oracle_max_call_ratio=base['target_calls']/ora['target_calls'],
                proxy_ratios={str(c):(base['target_calls']+c*base['proposed_rows'])/(early['target_calls']+c*early['proposed_rows']) for c in (0,.01,.04,.1,.2)})
    final=dict(files=hashes,split='Fig5 round0 owners 0-1/2-3; branch training owners 0-8/9-17; FinQA training lines 1-4/5-8. No Figure4 or official measured files opened.',
               chosen=dict(threshold=chosen[0],width=chosen[1]),train_priors=[dict(key=k,q=v) for k,v in sorted(priors.items())],result=result)
    (HERE/'result.json').write_text(json.dumps(final,indent=2)+'\n')
    print(chosen);print(json.dumps({k:(v['base']['target_calls'],v['early']['target_calls'],v['oracle']['target_calls'],round(v['proxy_ratios']['0.04'],3)) for k,v in result.items()},indent=2))

if __name__=='__main__':main()
