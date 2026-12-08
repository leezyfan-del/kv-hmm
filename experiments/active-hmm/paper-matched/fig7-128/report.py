"""Evaluate every RID, prompt SHA, generated token and stop before reporting a ratio."""
from collections import Counter,defaultdict
from itertools import combinations,zip_longest
from pathlib import Path
import argparse
import csv
import json


def report(root):
    arms={}
    for mode in ('capture','gpu','kvflow','hmm','natural-hmm'):
        d=root/mode
        if not (d/'summary.json').exists():continue
        rows=[json.loads(l) for l in (d/'requests.jsonl').read_text().splitlines()]
        assert len(rows)==512 and len({r['rid'] for r in rows})==512
        arms[mode]=(json.loads((d/'summary.json').read_text()),{r['rid']:r for r in rows})
    result={'arms':{k:v[0] for k,v in arms.items()},'pairs':{},'raw_frozen_sglang_normalized_time':{},'qualified_frozen_group_ratios':{},'qualified_sglang_normalized_group_latency':{},'qualified_sglang_normalized_mean_workflow_latency':{}}
    for a,b in combinations(arms,2):
        s,x=arms[a];t,y=arms[b]
        assert x.keys()==y.keys()
        inputs=outputs=0;bad=[];roles=defaultdict(Counter);options=Counter()
        for rid,left in x.items():
            right=y[rid]
            assert all(left[k]==right[k] for k in ('workflow_id','finqa_line','question_line_sha256','agent','stage'))
            same_input=left['prompt']==right['prompt'] and left['input_ids']==right['input_ids'] and left['prompt_sha256']==right['prompt_sha256']
            same_output=left['output_ids']==right['output_ids'] and left['finish_reason']==right['finish_reason']
            inputs+=same_input;outputs+=same_output
            roles[left['agent']]['total']+=1
            roles[left['agent']]['same_input']+=same_input
            roles[left['agent']]['same_output_and_stop']+=same_output
            roles[left['agent']]['same_input_but_changed_output']+=same_input and not same_output
            options[(same_input,same_output)]+=1
            if not(same_input and same_output):
                first=next((i for i,(k,m) in enumerate(zip_longest(left['output_ids'],right['output_ids'])) if k!=m),None)
                bad.append(dict(rid=rid,input_equal=same_input,first_output_difference_0based=first,
                    prompt_sha256=[left['prompt_sha256'],right['prompt_sha256']],cached=[left['cached_tokens'],right['cached_tokens']],
                    stop=[left['finish_reason'],right['finish_reason']]))
        if a in ('gpu','kvflow','hmm') and b in ('gpu','kvflow','hmm'):
            assert inputs==512 and s['reference_trace_sha256']==t['reference_trace_sha256']
            for k in ('actual_device_kv_tokens',):
                assert s[k]==t[k]
            if a!='gpu' and b!='gpu':assert s['device_host_token_pairs']==t['device_host_token_pairs']
            if a=='gpu':
                result['raw_frozen_sglang_normalized_time'][b]=dict(group=t['group_makespan_s']/s['group_makespan_s'],
                    mean_workflow=t['mean_workflow_s']/s['mean_workflow_s'],equal_output_stops=outputs,total=512)
            if outputs==512 and s['concurrent_inflight_http_peak']==t['concurrent_inflight_http_peak']==128:
                result['qualified_frozen_group_ratios'][a+'/'+b]=s['group_makespan_s']/t['group_makespan_s']
                if a=='gpu':
                    result['qualified_sglang_normalized_group_latency'][b]=t['group_makespan_s']/s['group_makespan_s']
                    result['qualified_sglang_normalized_mean_workflow_latency'][b]=t['mean_workflow_s']/s['mean_workflow_s']
        result['pairs'][a+'/'+b]=dict(common_requests=len(x),identical_inputs=inputs,identical_outputs_and_stops=outputs,
                                      by_role=dict(roles),input_output_contingency={f"input_equal={u},output_equal={v}":n for (u,v),n in options.items()},
                                      mismatches=bad)
    if 'capture' in arms:
        rows=arms['capture'][1].values()
        groups=defaultdict(list)
        for row in rows:
            if row['finqa_line']<=28:groups[(row['finqa_line'],row['agent'])].append(row)
        by_role=defaultdict(Counter)
        for (q,role),(a,b) in groups.items():
            by_role[role]['paired_duplicate_questions']+=1
            by_role[role]['same_inputs']+=a['input_ids']==b['input_ids']
            by_role[role]['same_output_and_stop']+=a['output_ids']==b['output_ids'] and a['finish_reason']==b['finish_reason']
        result['natural_capture_repeated_questions']=by_role
    with (root/'workflow-latency.csv').open('w',newline='') as fp:
        writer=csv.writer(fp)
        writer.writerow(['arm','workflow_id','instance','finqa_line','repeated_question','completion_from_group_start_s'])
        for arm,(summary,rows) in arms.items():
            for row in rows.values():
                if row['stage']==3:
                    writer.writerow([arm,row['workflow_id'],row['instance'],row['finqa_line'],row['instance']>100,
                                     summary['workflow_completion_from_release_barrier_s'][row['workflow_id']]])
    (root/'comparison.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print({k:v['group_makespan_s'] for k,v in result['arms'].items()},result['qualified_frozen_group_ratios'])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);report(p.parse_args().root)
