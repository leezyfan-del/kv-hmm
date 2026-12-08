"""Estimate the chance of workflow termination per clone on the original training split."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[3]/'runtime/kvflow-hmm-branch-start/python'))
from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM

base=here.parent/'fig4/training'
source=base/'b2.model.json'
train=base/'b2.jsonl'
model=AgentDistanceHMM.load(source)
blob=json.loads(source.read_text())
digest=hashlib.sha256(train.read_bytes()).hexdigest()
assert blob['metadata']['training_sha256']==digest and blob['metadata']['test_files_read'] is False
visits=np.zeros(len(model.initial))
ends=np.zeros_like(visits)
for line in train.read_text().splitlines():
    trajectory=json.loads(line)['roles']
    p=None
    for role in trajectory:
        p=model.update(p,role)
        visits+=p
    ends+=p
blob['metadata']['workflow_end_probabilities']=((1+ends)/(2+visits)).tolist()
blob['metadata']['workflow_end_model_source_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
(here/'b2-boundaries.model.json').write_text(json.dumps(blob)+'\n')
print(len(visits),'clones',sum(visits),'visits',sum(ends),'ends',digest)
