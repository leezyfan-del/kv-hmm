import itertools
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

# Train and test on a CPU-only machine without importing the inference server.
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python/sglang/srt"))
from hmm_shadow.model import (
    MISS_PREFIX,
    UNKNOWN_PREFIX,
    DiscreteHMM,
    Observation,
    PrefixMarkov,
    SecondOrderPrefixMarkov,
)


def observation(prefix, tokens=1, reason="length", gap=None):
    return Observation(prefix, tokens, reason, gap)


class TestShadowHMM(unittest.TestCase):
    def test_forward_and_expected_counts_match_enumerated_paths(self):
        prefixes = [UNKNOWN_PREFIX, MISS_PREFIX, "a", "b"]
        model = DiscreteHMM(
            prefixes, ["<unknown>", "length"], [0.9, 0.1],
            [[0.7, 0.3], [0.4, 0.6]],
            [
                [[0.01, 0.02, 0.8, 0.17], [0.02, 0.01, 0.07, 0.9]],
                np.full((2, 5), 0.2),
                [[0.1, 0.9], [0.2, 0.8]],
                np.full((2, 6), 1.0 / 6),
            ],
        )
        sequence = [observation("a"), observation("b"), observation("b")]
        symbols = np.array([model._encode(obs) for obs in sequence])
        state_counts = np.zeros((len(sequence), 2))
        transitions = np.zeros((2, 2))
        total = 0.0
        for path in itertools.product(range(2), repeat=len(sequence)):
            weight = model.initial[path[0]]
            for t, state in enumerate(path):
                if t:
                    weight *= model.transition[path[t - 1], state]
                for feature, value in enumerate(symbols[t]):
                    weight *= model.emissions[feature][state, value]
            state_counts[np.arange(len(path)), path] += weight
            for left, right in zip(path, path[1:]):
                transitions[left, right] += weight
            total += weight

        gamma, xi_sum = model._expectations(symbols)
        np.testing.assert_allclose(gamma, state_counts / total)
        np.testing.assert_allclose(xi_sum, transitions / total)
        posterior = None
        for obs in sequence:
            posterior = model.update(posterior, obs)
        np.testing.assert_allclose(posterior, (state_counts / total)[-1])
        expected = state_counts[-1] / total @ model.transition @ model.emissions[0]
        np.testing.assert_allclose(list(model.predict(posterior).values()), expected)

    def test_workflow_boundaries_and_unknown_symbols(self):
        sequences = [[observation("a")]] * 8 + [[observation("b")]]
        model = DiscreteHMM.fit(sequences, iterations=2)
        # With no observed transition, every transition row contains only pseudocounts.
        np.testing.assert_allclose(model.transition, np.ones((3, 3)) / 3)
        unseen = model.update(None, observation("new", 32768, "", 90))
        distribution = model.predict(unseen)
        self.assertAlmostEqual(sum(distribution.values()), 1.0)
        self.assertGreater(distribution[UNKNOWN_PREFIX], 0)
        self.assertGreater(distribution[MISS_PREFIX], 0)
        markov = PrefixMarkov.fit(sequences)
        self.assertEqual(markov.predict("b"), markov.predict("new"))
        self.assertGreater(markov.predict("new")["a"], markov.predict("new")["b"])

    def test_second_order_uses_within_workflow_triples_and_first_order_backoff(self):
        sequences = [list(map(observation, names)) for names in ("axa", "bxb")]
        model = SecondOrderPrefixMarkov.fit(iter(sequences), smoothing=0.5)
        first = PrefixMarkov.fit(sequences, smoothing=0.5)
        self.assertEqual(model.prefixes, first.prefixes)
        # Both workflows visit x; the preceding prefix resolves its next label.
        self.assertEqual(first.predict("x")["a"], first.predict("x")["b"])
        for source in ("a", "b"):
            dist = model.predict(source, "x")
            self.assertAlmostEqual(sum(dist.values()), 1.0)
            self.assertAlmostEqual(dist[source], 1.5 / (1 + len(dist) * 0.5))
        for previous in (None, "new", "x"):
            self.assertEqual(model.predict(previous, "x"), first.predict("x"))
        # x,a ends at a workflow boundary. Concatenation would predict b here.
        self.assertEqual(model.predict("x", "a"), first.predict("a"))

    def test_markov_source_and_artifact_validation(self):
        a, b = observation("a"), observation("b")
        samples = [[a, b], [b, a]]
        markov = PrefixMarkov.fit(samples)
        # Joining the workflows would create a spurious b -> b transition.
        self.assertAlmostEqual(markov.predict("b")["b"], markov.predict("b")[MISS_PREFIX])
        model = DiscreteHMM.fit(samples, iterations=3)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            model.save(path, metadata={"training_sha256": "test"})
            restored = DiscreteHMM.load(path)
            self.assertEqual(restored.metadata, {"training_sha256": "test"})
            np.testing.assert_array_equal(model.update(None, a), restored.update(None, a))
            data = json.loads(path.read_text())
            data["emissions"][0][0][0] = -1.0
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                DiscreteHMM.load(path)


if __name__ == "__main__":
    unittest.main()
