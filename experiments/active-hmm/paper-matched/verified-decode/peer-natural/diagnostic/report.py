"""Locate the emission path of the first divergence and compare physical KV and scores."""
from pathlib import Path
import json
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from report import compare

selected={"peer-verified-028-planning","peer-verified-029-executing","peer-verified-032-planning"}


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def metrics(event, j):
    return dict(position=event['start']+j,rows=len(event['target']),row=j,
                virtual_top2=event['multi_top2'][j],virtual_top2_scores=event['multi_logits'][j],
                serial_top2=event['b1_top2'][j],serial_top2_scores=event['b1_logits'][j],
                virtual_b1_max_logit_difference=event['score_max_abs_error'][j],
                key_max_absolute_difference=max(layer[j] for layer in event['key_max_abs_by_layer_and_row']),
                value_max_absolute_difference=max(layer[j] for layer in event['value_max_abs_by_layer_and_row']))


def summarize():
    series=here/'replay'
    m={arm:records(series/arm/'requests.jsonl') for arm in ('hmm-reference','hmm')}
    old={arm:records(here.parent/'heldout'/arm/'requests.jsonl') for arm in m}
    rerun={arm:compare(old[arm],m[arm]) for arm in m}
    rows={arm:records(series/arm/'scores.jsonl') for arm in m}
    cases={}
    for rid in sorted(selected):
        b1=next(r for r in m['hmm'] if r['rid']==rid)
        vr=next(r for r in m['hmm-reference'] if r['rid']==rid)
        assert b1['input_ids']==vr['input_ids']
        pos=next(i+1 for i,(a,b) in enumerate(zip(b1['output_ids'],vr['output_ids'])) if a!=b)
        base=next(e for e in rows['hmm'] if e['rid']==rid and e['start']==pos)
        assert base['prefix']==b1['output_ids'][:pos-1]
        events=[e for e in rows['hmm-reference'] if e['rid']==rid]
        upstream=[e for e in events if e['event']=='verification' and e['start']<=pos]
        path=next(e for e in events if (e['event']=='ordinary' and e['start']==pos) or
                  (e['event']=='verification' and e['start']<=pos<e['start']+len(e['accepted'])))
        kind=path['event']
        info=dict(position_1based=pos,original_top2=base['top2'],original_scores=base['top2_logits'],
                  emitted_original=b1['output_ids'][pos-1],emitted_candidate=vr['output_ids'][pos-1])
        if kind=='verification':
            j=pos-path['start'];info.update(metrics(path,j))
            kind=('target_bonus' if j==len(path['draft']) else 'accepted_draft'
                  if path['target'][j]==path['draft'][j] else 'target_correction')
        else:
            info.update(candidate_ordinary_top2=path['top2'],candidate_ordinary_scores=path['top2_logits'])
        info['emission_path']=kind
        previous=[e for e in upstream if e['accepted'] and e['start']+len(e['accepted'])<=pos]
        if previous:
            last=previous[-1];j=len(last['accepted'])-1
            info['last_previous_accepted_block']=dict(start=last['start'],last_emitted=last['start']+j,
                                                       slots=last['slots'][:j+1],last=metrics(last,j))
        info['prior_virtual_blocks']=[dict(start=e['start'],accepted=len(e['accepted']), rows=len(e['target']),
                  actual_b1_disagrees_in_accepted_prefix=sum(i!=j for i,j in zip(e['target'][:len(e['accepted'])],e['b1_target']))) for e in upstream]
        cases[rid]=info
    data=dict(diagnostic_vs_original_runs=rerun,first_disagreements=cases)
    (here/'result.json').write_text(json.dumps(data,indent=2)+'\n')
    print(json.dumps(cases,indent=2))


if __name__=='__main__':
    summarize()
