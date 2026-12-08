"""Hold the agent vocabulary and template policy fixed while eliminating useful transitions."""
from pathlib import Path
import hashlib
import json
import sys
import numpy as np

run = Path(__file__).resolve().parent
base = run.parent
project = base.parents[1]
backend = project / 'runtime/kvflow-hmm-template'
sys.path.insert(0, str(backend / 'python/sglang/srt'))
from hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner

trained = AgentDistanceHMM.load(base/'active-agent.json')
markov = AgentDistanceHMM.load(base/'active-markov.json')
trace_sha = hashlib.sha256((base/'train/train.jsonl').read_bytes()).hexdigest()
assert trained.metadata['training_sha256'] == markov.metadata['training_sha256'] == trace_sha
assert trained.agents == markov.agents and len(trained.agents) == 20
n = len(trained.agents)
uniform = AgentDistanceHMM(trained.agents, 1, np.full(n,1/n), np.full((n,n),1/n))
uniform.save(run/'uniform.json', metadata=dict(mode='fixed-uniform-control',
             vocabulary_source_training_sha256=trace_sha))
planner = AgentReusePlanner(uniform, confidence=.6)
for role in trained.agents:
    d = planner.observe('probe',role)
    assert d.abstained and d.distances == {role:0}
    assert all(abs(p-1/20) < 1e-12 for p in d.next_probabilities.values())
record = dict(source_commit='d258e33a5e3046f9d8d005b4cc2b613c5c76486c', workload='branch',
              cohort='confirmation', instances=8, gpu_tokens=3072, hicache_size=2,
              confidence=.6, uniform_mass=1/20, all_uniform_decisions_abstained=True,
              uniform_future_distances=0, training_log_sha256=trace_sha, model_sha256={})
for name,path in [('hmm',base/'active-agent.json'),('markov',base/'active-markov.json'),('uniform',run/'uniform.json')]:
    record['model_sha256'][name] = hashlib.sha256(path.read_bytes()).hexdigest()
(run/'conditions.json').write_text(json.dumps(record,indent=2)+'\n')
