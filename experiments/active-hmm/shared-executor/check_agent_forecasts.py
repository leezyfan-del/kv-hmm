"""Replay the frozen active policies on the actual held-out workflow IDs. Report next-role scores."""
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

run = Path(__file__).resolve().parent
project = run.parents[2]
sys.path.insert(0, str(project / 'runtime/kvflow-hmm-v1-full/python/sglang/srt'))
from hmm_shadow.agent_policy import AgentDistanceHMM

models = {name: AgentDistanceHMM.load(run / f'clones-{clones}.json')
          for name, clones in [('markov', 1), ('hmm', 2)]}
transitions = {name: model.first_hit_tables(1)[0] for name,model in models.items()}
groups = defaultdict(list)
for line in (run / 'trials/01-kvflow/client/requests.jsonl').read_text().splitlines():
    request = json.loads(line)
    groups[request['workflow_id']].append(request)
train_ids = {json.loads(l)['workflow_id'] for l in (run/'training.jsonl').read_text().splitlines()}
assert not (train_ids & groups.keys())

scores = defaultdict(lambda: dict(correct=0, count=0, total_nll=0.0))
states = defaultdict(lambda: defaultdict(lambda: dict(previous_agents=Counter(), next_agents=Counter())))
forecasts = []
for wid, requests in groups.items():
    assert [r['stage'] for r in requests] == list(range(10))
    posteriors = {name: None for name in models}
    for i, (row, next_row) in enumerate(zip(requests, requests[1:])):
        agent, target = row['agent'], next_row['agent']
        result = dict(rid=row['rid'], workflow_id=wid, stage=row['stage'], agent=agent, next_agent=target)
        shared = row['stage'] % 2 == 1
        for name,model in models.items():
            posterior = model.update(posteriors[name],agent)
            probabilities = posterior @ transitions[name]
            posteriors[name] = posterior
            top = model.agents[int(np.argmax(probabilities))]
            local = posterior.reshape(len(model.agents),model.clones)[model.agents.index(agent)]
            probability = probabilities[model.agents.index(target)]
            result[name] = dict(top1=top, next_agent_probability=float(probability),
                                clone_posterior=local.tolist(), probabilities=dict(zip(model.agents, probabilities.tolist())))
            for subset in ('all','shared' if shared else 'branch'):
                entry = scores[(name,subset)]
                entry['correct'] += top == target
                entry['count'] += 1
                entry['total_nll'] -= math.log(probability)
            if shared and name == 'hmm':
                bucket = states[agent][int(np.argmax(local))]
                bucket['previous_agents'][requests[i-1]['agent']] += 1
                bucket['next_agents'][target] += 1
        forecasts.append(result)
for entry in scores.values():
    entry['top1'] = entry['correct'] / entry['count']
    entry['nll_nats'] = entry.pop('total_nll') / entry['count']
report = dict(workflows=len(groups), unique_requests=sum(map(len,groups.values())),
              trained_instances=len(train_ids), predictions=len(forecasts),
              scores={name:{sub:scores[name,sub] for sub in ('all','shared','branch')} for name in models},
              shared_role_successors_by_argmax_clone=states,
              same_top1=sum(r['hmm']['top1']==r['markov']['top1'] for r in forecasts))
# A paired bootstrap resamples entire workflow instances, preserving within-run dependence.
per_instance = []
for wid in groups:
    shared_rows = [r for r in forecasts if r['workflow_id'] == wid and r['stage'] % 2 == 1]
    advantage = sum(int(r['hmm']['top1'] == r['next_agent']) - int(r['markov']['top1'] == r['next_agent'])
                    for r in shared_rows) / len(shared_rows)
    per_instance.append(advantage)
rng = np.random.default_rng(2025)
sampled = rng.choice(per_instance, size=(10000, len(per_instance)), replace=True).mean(axis=1)
report['shared_hmm_minus_markov_top1_by_workflow'] = dict(zip(groups, per_instance))
report['shared_top1_delta_paired_workflow_bootstrap95'] = np.quantile(sampled, [.025,.975]).tolist()
(run/'prediction-evaluation.json').write_text(json.dumps(report,indent=2)+'\n')
with (run/'offline-forecasts.jsonl').open('w') as out:
    for row in forecasts:
        out.write(json.dumps(row)+'\n')
print(json.dumps(report['scores'],indent=2))
