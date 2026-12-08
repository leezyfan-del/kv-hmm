"""Require exact ten-request compatibility before the counterbalanced 100-request pair."""
import json
from pathlib import Path
import subprocess
import sys

here=Path(__file__).resolve().parent
old=here.parent/'pp3'

def read(path):
    return json.loads(path.read_text())

def rows(directory):
    return list(map(json.loads,(directory/'requests.jsonl').read_text().splitlines()))

def check_pilot():
    a=rows(old/'pilot-10240/kvflow')
    b=rows(here/'pilot/hmm')
    results=[]
    for left,right in zip(a,b,strict=True):
        assert all(left[k]==right[k] for k in ['rid','round','stage','agent','prompt_tokens','prompt_sha256','finish_reason'])
        results.append(dict(rid=left['rid'],exact=left['output_ids']==right['output_ids'],
                            positions=sum(x==y for x,y in zip(left['output_ids'],right['output_ids'],strict=True))))
    stats=read(here/'pilot/hmm/internal-after.json')[0]['hmm_cache_stats']
    summary=dict(reused_baseline='../pp3/pilot-10240/kvflow',checks=results,
                 compact_actual_headers=stats.get('pp_compact_headers',0))
    (here/'pilot/comparison-to-original.json').write_text(json.dumps(summary,indent=2)+'\n')
    assert len(results)==10 and all(x['exact'] for x in results) and sum(x['positions'] for x in results)==320
    assert stats['pp_compact_headers'] > 0

def run(cohort,rounds,arms):
    with (here/(cohort+'.log')).open('x') as log:
        subprocess.run([sys.executable,'-u',str(here/'run_pp.py'),'--cohort',cohort,
                        '--rounds',str(rounds),'--arm',*arms],check=True,stdout=log,stderr=subprocess.STDOUT)

if __name__=='__main__':
    run('pilot',1,['hmm'])
    check_pilot()
    print('Compact pilot matches all 320 original tokens',flush=True)
    run('reverse',10,['kvflow','hmm'])
    print('Reverse series finished',flush=True)
