"""Run four isolated GPU1 processes for an unmeasured local reconstruction of Figure 4."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys


HERE=Path(__file__).resolve().parent
VERIFIED=HERE.parent
ROOT=VERIFIED.parents[3]
SRC=ROOT/'runtime/kvflow-hmm-delivery';REV='c97fc50b9fa01a24f488b80db6ca5bd957a4d84c'
BASE=ROOT/'runtime/kvflow-ab-baseline';OLD='1224da8efbd4c75ee84d20815ac171ccb25939d8'
PROFILE='fig4-4096-256-b2'
ORDER=['kvflow','hmm-adaptive-refresh','kvflow-adaptive-refresh','gpu']


def write(p,d):
    p.write_text(json.dumps(d,indent=2)+'\n')


def lock():
    for tree,rev in ((SRC,REV),(BASE,OLD)):
        git=['git','-C',str(tree)]
        assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==rev
        assert not subprocess.check_output(git+['status','--porcelain'])
    data=ROOT/'datasets/synthetic'
    manifest=next(row for row in json.loads((data/'manifest.json').read_text()) if row['profile']==PROFILE)
    assert hashlib.sha256((data/manifest['file']).read_bytes()).hexdigest()==manifest['sha256']
    d=dict(profile=manifest,order=ORDER,device=1,model='Meta-Llama-3.1-8B BF16',candidate_commit=REV,
           original_commit=OLD,host_gb=15,gpu_slots=13920,context=4640,admission=32,width=63,
           expected_sample='one complete process per cell; 2 prewarm requests per role plus 100 timed requests per arm',
           main_metric='sum of all ten serial ten-stage workflows including per-stage graph HTTP on graph arms; no server startup or prewarm',
           gates='always attempt all independent arms, report all errors; validate each actual original token array, stop reason and all 25,600 output positions before interpreting speeds')
    if (HERE/'design.json').exists():assert json.loads((HERE/'design.json').read_text())==d
    else:write(HERE/'design.json',d)


if __name__=='__main__':
    lock()
    status={}
    for arm in ORDER:
        cmd=[sys.executable,'-u',str(VERIFIED/'run.py'),'--device','1','--cohort',HERE.name,'--profile',PROFILE,'--rounds','10',
              '--width','63','--admission','32','--host-gb','15','--candidate-source',str(SRC),'--candidate-revision',REV,'--arm',arm]
        with (HERE/f'{arm}-driver.log').open('x') as out:
            rc=subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT).returncode
        status[arm]=rc
        write(HERE/'status.json',status)
        print(arm,rc,flush=True)
    sys.exit(0 if all(rc==0 for rc in status.values()) else 1)
