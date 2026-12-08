"""Join identical workflow IDs at the first input and output difference."""
from collections import Counter,defaultdict
from itertools import zip_longest
from pathlib import Path
import json

HERE=Path(__file__).resolve().parent
BASE=HERE.parent/'runs'

def load(folder):
    rows=[json.loads(s) for s in (folder/'requests.jsonl').read_text().splitlines()]
    assert len(rows)==len({r['rid'] for r in rows})==512
    return {r['rid']:r for r in rows}

def compare(left,right):
    assert left.keys()==right.keys()
    counts=Counter();roles=defaultdict(Counter);mismatches=[]
    for rid,a in left.items():
        b=right[rid];role=a['agent'];sa,sb=a['output_ids'],b['output_ids']
        same_input=a['input_ids']==b['input_ids']
        assert same_input==(a['prompt_sha256']==b['prompt_sha256'])
        cache=a['cached_tokens']==b['cached_tokens']
        identical=sa==sb and a['finish_reason']==b['finish_reason']
        i=next((i for i,(x,y) in enumerate(zip_longest(sa,sb)) if x!=y),None)
        key=f"input_{'same' if same_input else 'changed'}__cache_{'same' if cache else 'different'}"
        counts[key]+=1;counts[key+'_mismatch']+=not identical
        roles[role]['total']+=1;roles[role]['same_input']+=same_input;roles[role]['exact_output_stop']+=identical
        if not identical:
            if same_input and cache:roles[role]['same_input_cache_but_different_output']+=1
            if same_input and i==0:roles[role]['same_input_differs_first_generated_token']+=1
            mismatches.append(dict(rid=rid,role=role,line=a['finqa_line'],same_input=same_input,
                prompt_sha256=[a['prompt_sha256'],b['prompt_sha256']],cached=[a['cached_tokens'],b['cached_tokens']],
                first_difference_0based=i,common_output_before=i if i is not None else len(sa),
                differing_tokens=[x[i] if i is not None and i<len(x) else None for x in (sa,sb)],
                finish_reason=[a['finish_reason'],b['finish_reason']]))
    return dict(full_outputs_and_stops=512-len(mismatches),strata=counts,roles=roles,mismatches=mismatches)

def audit():
    modes={m:load(BASE/m) for m in ('capture','kvflow','hmm','natural-hmm','gpu')}
    pairs={(a+'/'+b):compare(modes[a],modes[b]) for a,b in [('capture','kvflow'),('kvflow','hmm'),('capture','natural-hmm')]}
    focus={}
    for rid in ('peer128-104-planning','peer128-004-planning'):
        focus[rid]={m:dict(prompt_sha256=rows[rid]['prompt_sha256'],cached=rows[rid]['cached_tokens'],
                first=rows[rid]['output_ids'][0],input_length=len(rows[rid]['input_ids']),
                output_length=len(rows[rid]['output_ids'])) for m,rows in modes.items()}
    assert len({r['prompt_sha256'] for v in focus.values() for r in v.values()})==1
    for role,prev in [('executing','planning'),('expressing','executing'),('reviewing','expressing')]:
        links=Counter()
        for rid,a in modes['capture'].items():
            if a['agent']!=role:continue
            b=modes['natural-hmm'][rid]
            previous=f"{a['workflow_id']}-{prev}"
            same_upstream_text=modes['capture'][previous]['output_text']==modes['natural-hmm'][previous]['output_text']
            assert (a['input_ids']==b['input_ids'])==same_upstream_text
            links['identical_upstream_text_and_child_input' if same_upstream_text else 'changed_upstream_text_and_child_input']+=1
        pairs['capture/natural-hmm']['roles'][role].update(links)
    result=dict(pairs=pairs,focus=focus)
    (HERE/'historical.json').write_text(json.dumps(result,indent=2)+'\n')
    for pair,g in pairs.items():
        print(pair,g['full_outputs_and_stops'],dict(g['strata']))
        print({r:(v['same_input_differs_first_generated_token'],v['same_input_cache_but_different_output']) for r,v in g['roles'].items()})

if __name__=='__main__':audit()
