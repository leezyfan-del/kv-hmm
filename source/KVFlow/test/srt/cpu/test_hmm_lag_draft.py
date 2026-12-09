import itertools
import math
import unittest

from sglang.srt.hmm_shadow.lag_draft import LagDraft


class LagDraftTests(unittest.TestCase):
    def test_forward_matches_hidden_path_enumeration(self):
        observations = [7, 2, 7]
        model = LagDraft(32)
        totals = [0.] * len(model.prior)
        for path in itertools.product(range(len(totals)), repeat=len(observations)):
            probability = model.prior[path[0]]
            for t, (lag, token) in enumerate(zip(path, observations)):
                if t:
                    probability *= ((1-model.REDRAW) * (path[t-1] == lag)
                                    + model.REDRAW * model.prior[lag])
                background = 1/32 if t == 0 else 0.5/32 + 0.5*observations[:t].count(token)/t
                emission = background
                if 0 < lag <= t:
                    emission = (1-model.COPY)*background + model.COPY*(observations[t-lag] == token)
                probability *= emission
            totals[path[-1]] += probability
        model.update(observations)
        for mass, actual in zip(totals, model.posterior):
            self.assertTrue(math.isclose(mass/sum(totals), actual, rel_tol=1e-10))

    def test_true_lag_survives_short_accidental_repetitions(self):
        history = [8, 8, 5] * 24 + [8, 8]
        model = LagDraft(512)
        for end in (19, 36, len(history)):
            model.update(history[:end])
        self.assertEqual(model.block(6), [5, 8, 8, 5, 8, 8])
        self.assertEqual(model.counts.total(), 32)
        fresh = LagDraft(512)
        fresh.update(history)
        self.assertEqual(fresh.posterior, model.posterior)
        self.assertEqual(fresh.block(6), model.block(6))

    def test_no_periodic_evidence(self):
        model = LagDraft(2048)
        model.update(list(range(100)))
        self.assertEqual(model.block(6), [])
        self.assertEqual(len(model.counts), 32)
