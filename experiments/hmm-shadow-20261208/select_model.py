"""Exploratory validation on the train cohort. Run before generating the fresh test cohort."""
import json
import runpy
from pathlib import Path
from types import SimpleNamespace

run = Path(__file__).resolve().parent
api = runpy.run_path(str(run.parents[1] / 'source/KVFlow/scripts/hmm_shadow.py'))
DiscreteHMM, Scores, observations, read_trace, train = [
    api[key] for key in ('DiscreteHMM', 'Scores', 'observations', 'read_trace', 'train')
]

rows = read_trace(run / 'train.jsonl')[0]
fit, validation = [], []
for segment in rows:
    index = int(segment[0]['workflow_id'].removeprefix('train-'))
    (fit if index < 18 else validation).append(segment)
assert len(fit) == 18 and len(validation) == 6
candidates = []
for states in (3, 4, 5, 6):
    for seed in (0, 1, 2):
        model = DiscreteHMM.fit(observations(fit), n_states=states, iterations=40, seed=seed)
        scores = Scores()
        for sequence in observations(validation):
            posterior = None
            for current, following in zip(sequence, sequence[1:]):
                posterior = model.update(posterior, current)
                scores.add(model.predict(posterior), following.prefix)
        candidates.append(dict(states=states, seed=seed, **scores.summary()))
winner = min(candidates, key=lambda row: (row['next_class_nll_nats'], row['states'], row['seed']))
record = dict(selection_metric="minimum validation next_class_nll_nats, tie-break smaller states then seed",
              fit_instances=[s[0]['workflow_id'] for s in fit],
              validation_instances=[s[0]['workflow_id'] for s in validation],
              fresh_test_indices=[12, 35], candidates=candidates, selected=winner)
(run / 'selection.json').write_text(json.dumps(record, indent=2) + '\n')
print(winner)
print(train(SimpleNamespace(log=run / 'train.jsonl', model=run / 'selected-model.json',
                            states=winner['states'], iterations=40, seed=winner['seed'])))
