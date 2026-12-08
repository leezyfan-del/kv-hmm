"""Fit role-order HMMs from disjoint synthetic trajectories; never open test assets."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[3]
source = root/'runtime/kvflow-hmm-confirmed'
sys.path.insert(0, str(root/'scripts'))
sys.path.insert(0, str(source/'python/sglang/srt'))
from make_traces import workflow
from hmm_shadow.agent_policy import AgentDistanceHMM

for branches in (1,2):
    sequences = []
    samples = []
    for seed in range(380000,380032):
        # Only role observations from distinct synthetic runs enter fitting.
        simulated = workflow(seed, 0, branches, fixed=12, dynamic=4, rounds=10)
        for invocation, steps in enumerate(simulated['runs']):
            order = [s['agent'] for s in steps]
            samples.append(dict(seed=seed, invocation=invocation, roles=order))
            sequences.append(order)
    folder = here/'training'
    folder.mkdir(exist_ok=True)
    trace = folder/f'b{branches}.jsonl'
    trace.write_text(''.join(json.dumps(s)+'\n' for s in samples))
    digest = hashlib.sha256(trace.read_bytes()).hexdigest()
    model = AgentDistanceHMM.fit(sequences, clones=2, iterations=20)
    model.save(folder/f'b{branches}.model.json', metadata=dict(training_sha256=digest,
               training_seeds=[380000,380031], observations=sum(map(len,sequences)),
               sequences=len(sequences), clones=2, iterations=20,
               generator='scripts/make_traces.py:workflow', test_files_read=False))
