"""Compare logged online posteriors and probabilities with offline replay, joined by request ID."""
import argparse
import json
import runpy
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
for key in ('trace', 'model', 'client'):
    parser.add_argument(key)
args = parser.parse_args()
run = Path(__file__).resolve().parent
api = runpy.run_path(str(run.parents[1] / 'source/KVFlow/scripts/hmm_shadow.py'))
train = api['read_trace'](run / 'train.jsonl')[0]
test = api['read_trace'](run / args.trace)[0]
model = api['DiscreteHMM'].load(run / args.model)
markov = api['PrefixMarkov'].fit(api['observations'](train))
client = {r['rid']: r for line in (run / args.client / 'requests.jsonl').read_text().splitlines()
          if (r := json.loads(line))}
matched = set()
executor = {'hmm': api['Scores'](), 'markov': api['Scores']()}
phases = defaultdict(lambda: dict(map_states=Counter(), actual_next_agents=Counter(),
                                  predicted_next_agents=Counter()))
err = dict(posterior=0., forecast=0.)
id_by_prefix = {r['prefix']: r['agent_id'] for seq in test for r in seq}
for seq in test:
    previous = None
    for i, row in enumerate(seq):
        req = client[row['rid']]
        assert req['workflow_id'] == row['workflow_id'] and req['step'] == row['step']
        assert row['rid'] not in matched and req['cached_tokens'] == row['matched_tokens'] == 96
        assert req['finish_reason']['type'] == row['stop_reason'] and len(req['output_ids']) == row['output_tokens']
        matched.add(row['rid'])
        previous = model.update(previous, row['observation'])
        err['posterior'] = max(err['posterior'], float(np.max(np.abs(previous - row['posterior']))))
        distribution = model.predict(previous)
        online = {c['prefix']: c['probability'] for c in row['next_prefixes']}
        online[api['UNKNOWN_PREFIX']] = row['unknown_probability']
        online[api['MISS_PREFIX']] = row['miss_probability']
        assert row['other_prefix_probability'] < 1e-12 and distribution.keys() == online.keys()
        err['forecast'] = max(err['forecast'], max(abs(v - online[k]) for k,v in distribution.items()))
        if row['agent_id'] != '1' or i + 1 == len(seq):
            continue
        following = seq[i+1]
        target = following['prefix']
        executor['hmm'].add(distribution, target)
        executor['markov'].add(markov.predict(row['prefix']), target)
        ph = phases[req['phase']]
        ph['map_states'][int(np.argmax(previous))] += 1
        ph['actual_next_agents'][following['agent_id']] += 1
        ph['predicted_next_agents'][id_by_prefix[row['next_prefixes'][0]['prefix']]] += 1
assert matched == set(client)
assert all(v < 1e-12 for v in err.values())
print(json.dumps(dict(checked_requests=len(matched), max_abs_error=err,
                      shared_executor={key: value.summary() for key, value in executor.items()},
                      executor_by_client_phase=phases), indent=2))
