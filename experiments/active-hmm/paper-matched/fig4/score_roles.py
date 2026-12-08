"""Score the next-role forecast on each immutable Fig. 4 trace before observing its successor."""
import hashlib
import json
import math
import statistics
import sys

from run import here, load_profile, root

sys.path.insert(0, str(root / "runtime/kvflow-hmm-confirmed/python/sglang/srt"))
from hmm_shadow.agent_policy import AgentDistanceHMM


def score(model, rounds):
    next_role = model.first_hit_tables(1)[0]
    index = {role: i for i, role in enumerate(model.agents)}
    top_one = top_two = 0
    losses = []
    for steps in rounds:
        posterior = None
        for current, following in zip(steps, steps[1:]):
            posterior = model.update(posterior, current[0])
            probabilities = posterior @ next_role
            truth = index[following[0]]
            assert math.isclose(sum(probabilities), 1)
            ordered = sorted(range(len(probabilities)), key=lambda i: (-probabilities[i], i))
            top_one += truth == ordered[0]
            top_two += truth in ordered[:2]
            losses.append(-math.log(probabilities[truth]))
    return dict(transitions=len(losses), top_one=top_one, top_two=top_two,
                mean_negative_log_probability_nats=statistics.mean(losses))


def main():
    results = {}
    manifest = json.loads((root / "datasets/synthetic/manifest.json").read_text())
    for branches in (1, 2):
        training = here / "training" / f"b{branches}.jsonl"
        sequences = [json.loads(row)["roles"] for row in training.read_text().splitlines()]
        trained = AgentDistanceHMM.load(training.with_suffix(".model.json"))
        assert trained.metadata["training_sha256"] == hashlib.sha256(training.read_bytes()).hexdigest()
        first_order = AgentDistanceHMM.fit(sequences, clones=1, iterations=20)
        assert first_order.agents == trained.agents
        for entry in manifest:
            if not entry["profile"].startswith("fig4-") or entry["branches"] != branches:
                continue
            profile, _, _, rounds, _ = load_profile(entry["profile"])
            results[entry["profile"]] = dict(
                trace_sha256=profile["sha256"], training_sha256=trained.metadata["training_sha256"],
                first_order=score(first_order, rounds), hmm=score(trained, rounds))
    out = here / "role-scores.json"
    out.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
