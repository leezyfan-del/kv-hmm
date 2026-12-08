"""Audit all old/new pairs and produce the matched-run, GPU-only-normalized comparison."""
from collections import Counter
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import statistics
import struct
import subprocess
import sys

import run


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def original_trace():
    data=run.ROOT/'datasets/synthetic'/f'{run.PROFILE}.jsonl.gz'
    assert run.sha(data)==run.read(run.HERE/'design.json')['source_gzip_sha256']
    decoded=json.loads(gzip.decompress(data.read_bytes()))
    expected=[]
    for n,seq in enumerate(decoded['runs'],1):
        for j,evt in enumerate(seq,1):
            prompt=decoded['agents'][evt['agent']] + evt['suffix']
            digest=hashlib.sha256(struct.pack('<'+'I'*len(prompt),*prompt)).hexdigest()
            expected.append((f'{run.PROFILE}-invocation-{n}-stage-{j}',n,j,evt['agent'],len(prompt),digest))
    return expected


def checked_rows(directory,expected):
    records=rows(directory/'requests.jsonl')
    assert len(records)==100
    keys=('rid','round','stage','agent','prompt_tokens','prompt_sha256')
    assert [tuple(rec[k] for k in keys) for rec in records]==expected
    assert all(rec['finish_reason']=={'type':'length','length':256} and len(rec['output_ids'])==256 for rec in records)
    return records


def exact(a,b):
    different=[]
    positions=0
    for x,y in zip(a,b,strict=True):
        mismatches=[i for i,(u,v) in enumerate(zip(x['output_ids'],y['output_ids'],strict=True)) if u!=v]
        positions+=len(x['output_ids'])-len(mismatches)
        if mismatches:
            different.append(dict(rid=x['rid'],first_index=mismatches[0],different_ids=len(mismatches)))
    return dict(exact_sequences=100-len(different),equal_positions=positions,differences=different)


def main():
    design=run.read(run.HERE/'design.json')
    assert run.read(run.HERE/'status.json')=={name:0 for name in run.ORDER}
    old=run.read(run.BASE/'report.json')
    # Only the new cohort is re-reported. Leave the earlier report as recorded.
    subprocess.run([sys.executable,str(run.VERIFIED/'report.py'),run.HERE.name],check=True,stdout=subprocess.DEVNULL)
    new=run.read(run.HERE/'report.json')
    assert old['settings']==new['settings']
    expected=original_trace()
    all_rows={}
    for name,sha in design['historical_requests_sha256'].items():
        path=run.BASE/name
        assert run.sha(path/'requests.jsonl')==sha
        all_rows['first/'+name]=checked_rows(path,expected)
    new_metrics={}
    for name in run.ORDER:
        path=run.HERE/name
        cfg=run.read(path/'server-config.json')
        launch=run.read(path/'launch.json')
        assert launch['environment']['CUDA_VISIBLE_DEVICES']=='1'
        backend='kvflow-hmm-verify-repair' if name=='hmm-period-refresh' else 'kvflow-ab-baseline'
        assert launch['source_commit']==run.COMMITS[backend]
        assert cfg['enable_hierarchical_cache']==(name!='gpu')
        if name!='gpu':
            # The new process should differ from its historical equivalent only in port.
            previous=run.read(run.BASE/name/'launch.json')['command']
            command=launch['command'][:]
            previous[previous.index('--port')+1]=command[command.index('--port')+1]
            assert previous==command
        data=checked_rows(path,expected)
        all_rows['reverse/'+name]=data
        sampling=rows(run.HERE/f'{name}-hardware.jsonl')
        measured=[s for s in sampling if s.get('approx_measured')]
        assert measured and all(s['uuid']==run.GPU_UUID for s in measured)
        hardware={key:dict(min=min(s[key] for s in measured),median=statistics.median(s[key] for s in measured),max=max(s[key] for s in measured))
                  for key in ('sm_mhz','mem_mhz','power_w','temp_c','gpu_util_percent')}
        summary=new['arms'][name]
        new_metrics[name]=dict(elapsed_s=summary['series_s'],round_s=summary['round_s'],sample_sd_s=statistics.stdev(summary['round_s']),
                         mean_workflow_s=statistics.mean(summary['round_s']),output_tokens_s=25600/summary['series_s'],
                         cached_tokens=sum(r['cached_tokens'] for r in data),clock_samples=len(measured),hardware=hardware,
                         speedup_vs_gpu=new['arms']['gpu']['series_s']/summary['series_s'],
                         speedup_vs_graph=new['arms']['kvflow']['series_s']/summary['series_s'])
    pairs={f'{a} vs {b}':exact(all_rows[a],all_rows[b]) for a,b in itertools.combinations(all_rows,2)}
    by_group=[(old['arms']['kvflow']['series_s'],old['arms']['hmm-period-refresh']['series_s']),
              (new['arms']['kvflow']['series_s'],new['arms']['hmm-period-refresh']['series_s'])]
    report=dict(registered_order=run.ORDER,first_cohort_verified_unchanged=True,settings=new['settings'],new_metrics=new_metrics,
                all_nine_run_pairs=pairs,complete_exact_pairs=sum(p['exact_sequences']==100 for p in pairs.values()),
                mismatched_pair_counts=dict(Counter(p['exact_sequences'] for p in pairs.values())),
                first_then_repeat_hmm_over_kvflow=[b/c for b,c in by_group],
                ratio_of_two_process_medians=statistics.median(x for x,y in by_group)/statistics.median(y for x,y in by_group),
                independent_processes={'gpu':1,'hmm-period-refresh':2,'kvflow':2})
    run.write(run.HERE/'cross-cohort.json',report)
    print(report['first_then_repeat_hmm_over_kvflow'],report['ratio_of_two_process_medians'],report['mismatched_pair_counts'])


if __name__=='__main__':
    main()
