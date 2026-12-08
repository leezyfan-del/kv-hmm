import itertools
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python/sglang/srt"))
from hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner


class TestAgentDistanceHMM(unittest.TestCase):
    def test_first_passage_matches_exhaustive_paths(self):
        model = AgentDistanceHMM(["a", "b"], 1, [0.5, 0.5], [[0.8, 0.2], [0.4, 0.6]])
        tables = model.first_hit_tables(4)
        for start, target, h in itertools.product(range(2), range(2), range(1, 5)):
            expected = 0.
            for path in itertools.product(range(2), repeat=h):
                if target in path:
                    expected += np.prod([model.transition[i, j]
                                         for i, j in zip((start,) + path[:-1], path)])
            self.assertAlmostEqual(tables[h - 1, start, target], expected)
        # P(B by step 4 | A) exceeds P(B at exactly step 4 | A).
        self.assertGreater(tables[3, 0, 1], np.linalg.matrix_power(model.transition, 4)[0, 1])

    def test_shared_agent_can_have_distinct_future_visits(self):
        # No graph, prefix matches, stage labels or token data are supplied.
        samples = [list("axaybxb") for _ in range(8)]
        model = AgentDistanceHMM.fit(samples, clones=2, iterations=10)
        planner = AgentReusePlanner(model)
        planner.observe("w0", "a")
        early = planner.observe("w0", "x")
        for agent in "ayb":
            planner.observe("w0", agent)
        late = planner.observe("w0", "x")
        self.assertGreater(early.next_probabilities["a"], .9)
        self.assertGreater(late.next_probabilities["b"], .9)
        self.assertEqual((early.distances["a"], late.distances["b"]), (1, 1))
        self.assertFalse(early.abstained or late.abstained)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "agent.json"
            model.save(path, metadata={"source": "test"})
            loaded = AgentDistanceHMM.load(path)
            self.assertEqual(loaded.metadata["source"], "test")
            np.testing.assert_allclose(model.first_hit_tables(4), loaded.first_hit_tables(4))

    def test_independent_instances_graph_merge_and_idle_expiry(self):
        m = AgentDistanceHMM.fit([list("abcdab"), list("cdabcd")] * 8, iterations=5)
        with patch("hmm_shadow.agent_policy.time.monotonic", side_effect=[0, 1, 2, 3, 20]):
            planner = AgentReusePlanner(m, idle_seconds=5)
            planner.observe("left", "a")  # Protect b for left.
            decision = planner.observe("right", "c")  # Protect d for right.
            self.assertEqual([decision.distances[k] for k in "bd"], [1, 1])
            separate = planner.observe("right", "d", graph_distances={"b": 0, "external": 1})
            self.assertGreater(separate.next_probabilities["a"], .9)
            self.assertEqual(separate.distances["b"], 0)
            self.assertEqual(separate.distances["external"], 1)
            planner.observe("left", "a")
            expired = planner.observe("right", "c")
            self.assertGreater(expired.distances["b"], 1)

    def test_uncertain_and_unseen_accesses_do_not_speculate(self):
        m = AgentDistanceHMM.fit([list("ab"), list("ac")] * 8, iterations=5)
        planner = AgentReusePlanner(m, confidence=.9)
        start = planner.observe("w", "a")
        self.assertTrue(start.abstained)
        self.assertEqual(start.distances, {"a": 0})
        self.assertAlmostEqual(sum(start.next_probabilities.values()), 1.)
        unknown = planner.observe("w", "unknown", {"c": 1})
        self.assertTrue(unknown.abstained)
        self.assertEqual(unknown.next_probabilities, {})
        self.assertEqual(unknown.distances, {"unknown": 0, "c": 1})


if __name__ == "__main__":
    unittest.main()
