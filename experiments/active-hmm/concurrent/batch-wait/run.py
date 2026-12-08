import argparse
import json
from pathlib import Path
import re
import statistics
import sys
from types import SimpleNamespace
from unittest.mock import patch
import importlib.util

BASE=Path(__file__).resolve().parent
P=BASE.parent
ROOT=P.parents[2]
s=importlib.util.spec_from_file_location('by_wave', P/'run.py')
wave=importlib.util.module_from_spec(s);s.loader.exec_module(wave);wave.TERMINAL_GRAPH=True
p=argparse.ArgumentParser();p.add_argument('name');p.add_argument('ms',type=float);args=p.parse_args()
arm='hmm' if args.ms>=0 else 'kvflow'
params=SimpleNamespace(profile='branch',cohort='heldout-concurrent-v1',instances=4,
    candidate_source=ROOT/'runtime/kvflow-hmm-batch-wait',candidate_flag=['--hmm-cache-batch-wait-ms',str(max(0,args.ms))],baseline_source=ROOT/'runtime/kvflow-ab-baseline',device='1',tokens=3072,log_level='info',audit=False,audit_waits=False,instance_offset=0,markov_model=None,model=P.parent/'active-agent.json')
out=BASE/args.name
with patch.object(wave.runner,'replay',wave.replay): wave.runner.serve_one(params,arm,out)
lines=(out/'server.log').read_text()
prefills=re.findall(r'Prefill batch. #new-seq: (\d+).*?#running-req: (\d+)',lines)
r=json.loads((out/'client/summary.json').read_text())
r.update(batched_prefills=sum(int(n)>=2 for n,running in prefills),prefills_alongside_running=sum(int(running)>0 for _,running in prefills))
(out/'client/summary.json').write_text(json.dumps(r,indent=2)+'\n')
print(r,flush=True)
