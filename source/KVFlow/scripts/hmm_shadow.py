"""Train or evaluate a next-prefix model on complete KVFlow shadow JSONL traces."""
import argparse
import hashlib
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

# Offline commands need only NumPy, even when SGLang and CUDA are unavailable.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python/sglang/srt"))
from hmm_shadow.model import (
    MISS_PREFIX, UNKNOWN_PREFIX, DiscreteHMM, Observation, PrefixMarkov, SecondOrderPrefixMarkov,
)
from hmm_shadow.trace import owner_count, read_trace


def observations(segments):
    return [[row["observation"] for row in segment] for segment in segments]


def train(args):
    segments, owners, checksum = read_trace(args.log)
    if sum(len(rows) - 1 for rows in segments) == 0:
        raise ValueError("no within-instance transitions in training trace")
    model = DiscreteHMM.fit(observations(segments), n_states=args.states,
                            iterations=args.iterations, seed=args.seed)
    metadata = dict(training_sha256=checksum, instances=owner_count(segments),
                    excluded_overlap_instances=len(owners) - owner_count(segments), segments=len(segments),
                    observations=sum(map(len, segments)), states=args.states,
                    iterations=args.iterations, seed=args.seed)
    if args.model.resolve() == args.log.resolve():
        raise ValueError("use distinct paths for log and model")
    args.model.parent.mkdir(parents=True, exist_ok=True)
    model.save(args.model, metadata=metadata)
    return metadata


class Scores:
    def __init__(self):
        self.transitions = self.nonmiss = self.oov = self.hits = self.top3 = 0
        self.loss = 0.

    def add(self, distribution, target):
        self.transitions += 1
        self.oov += target not in distribution
        self.loss -= math.log(distribution.get(target, distribution[UNKNOWN_PREFIX]))
        if target == MISS_PREFIX:
            return
        self.nonmiss += 1
        candidates = sorted((p for p in distribution if p not in (UNKNOWN_PREFIX, MISS_PREFIX)),
                            key=lambda p: (-distribution[p], p))
        self.hits += target in candidates[:1]
        self.top3 += target in candidates[:3]

    def summary(self):
        return dict(next_observations=self.transitions, next_matched_prefixes=self.nonmiss,
                    unseen_targets=self.oov, top1_hits=self.hits,
                    exact_prefix_top1=self.hits / self.nonmiss if self.nonmiss else None,
                    exact_prefix_top3=self.top3 / self.nonmiss if self.nonmiss else None,
                    next_class_nll_nats=self.loss / self.transitions)


def check_online(row, posterior, distribution):
    ranked = sorted((p for p in distribution if p not in (MISS_PREFIX, UNKNOWN_PREFIX)),
                    key=lambda p: (-distribution[p], p))[:5]
    listed = row["next_prefixes"]
    probabilities = [distribution[p] for p in ranked]
    remainder = 1 - sum(probabilities) - distribution[MISS_PREFIX] - distribution[UNKNOWN_PREFIX]
    if (
        [item["prefix"] for item in listed] != ranked
        or not np.allclose([item["probability"] for item in listed], probabilities)
        or np.shape(row["posterior"]) != posterior.shape
        or not np.allclose(row["posterior"], posterior)
        or not math.isclose(row["miss_probability"], distribution[MISS_PREFIX])
        or not math.isclose(row["unknown_probability"], distribution[UNKNOWN_PREFIX])
        or not math.isclose(row["other_prefix_probability"], remainder, abs_tol=1e-12)
    ):
        raise ValueError(f"online prediction differs from replay for request {row['rid']}")


def evaluate(args):
    training, train_owners, checksum = read_trace(args.train_log)
    testing, test_owners, _ = read_trace(args.test_log)
    model_bytes = args.model.read_bytes()
    model_hash = hashlib.sha256(model_bytes).hexdigest()
    model = DiscreteHMM.loads(model_bytes)
    if model.metadata.get("training_sha256") != checksum:
        raise ValueError("model was not fitted on this training log by the train command")
    if train_owners & test_owners:
        raise ValueError("train and test contain shared workflow instances")
    training_observations = observations(training)
    second_order = SecondOrderPrefixMarkov.fit(training_observations)
    baseline = second_order.first_order
    hmm_scores, markov_scores, second_order_scores = Scores(), Scores(), Scores()
    successors = defaultdict(lambda: defaultdict(Counter))
    online = on_time = verified = 0
    for rows in testing:
        posterior = None
        for i, row in enumerate(rows):
            obs = row["observation"]
            posterior = model.update(posterior, obs)
            distribution = model.predict(posterior)
            is_online = row["model_sha256"] == model_hash
            if is_online:
                check_online(row, posterior, distribution)
                verified += 1
            if i + 1 == len(rows):
                break
            following = rows[i + 1]
            target = following["prefix"]
            hmm_scores.add(distribution, target)
            markov_scores.add(baseline.predict(obs.prefix), target)
            previous_prefix = rows[i - 1]["prefix"] if i else None
            second_order_scores.add(second_order.predict(previous_prefix, obs.prefix), target)
            successors[obs.prefix][int(posterior.argmax())][target] += 1
            if is_online:
                online += 1
                on_time += row["recorded_at"] <= following["arrived_at"]
    if not hmm_scores.transitions:
        raise ValueError("no within-instance transitions in test trace")
    # These are held-out counts grouped by filtered state, independent of the next label.
    phase_examples = {p: dict(states) for p, states in successors.items()
                      if len(states) > 1 and p != MISS_PREFIX}
    return dict(training_instances=owner_count(training), test_instances=owner_count(testing),
                excluded_overlap_training_instances=len(train_owners) - owner_count(training),
                excluded_overlap_test_instances=len(test_owners) - owner_count(testing),
                online_rows_verified=verified,
                test_segments=len(testing), hmm=hmm_scores.summary(),
                first_order_markov=markov_scores.summary(),
                second_order_markov=second_order_scores.summary(),
                online_forecasts_with_next_request=online, ready_by_next_arrival=on_time,
                observed_successors_by_prefix_and_map_state=phase_examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    fit = sub.add_parser("train")
    fit.add_argument("--log", type=Path, required=True)
    fit.add_argument("--model", type=Path, required=True)
    fit.add_argument("--states", type=int, default=3)
    fit.add_argument("--iterations", type=int, default=40)
    fit.add_argument("--seed", type=int, default=0)
    fit.set_defaults(command=train)
    test = sub.add_parser("evaluate")
    test.add_argument("--train-log", type=Path, required=True)
    test.add_argument("--test-log", type=Path, required=True)
    test.add_argument("--model", type=Path, required=True)
    test.set_defaults(command=evaluate)
    args = parser.parse_args()
    try:
        result = args.command(args)
    except (ValueError, OSError) as exc:
        parser.exit(2, f"{exc}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
