"""Forward filtering for a background state and eight periodic copy states."""
from collections import Counter, deque


class LagDraft:
    LAGS = 8
    REDRAW = 0.03
    COPY = 0.96

    def __init__(self, vocab_size):
        self.vocab_size = vocab_size
        weights = [1 / k for k in range(1, self.LAGS + 1)]
        self.prior = [0.85] + [0.15 * w / sum(weights) for w in weights]
        self.posterior = self.prior.copy()
        self.seen = 0
        self.recent = deque(maxlen=32)
        self.counts = Counter()

    def _transition(self):
        # With probability REDRAW, sample a new mode from the initial distribution.
        return [(1 - self.REDRAW) * p + self.REDRAW * q
                for p, q in zip(self.posterior, self.prior, strict=True)]

    def update(self, outputs):
        for i in range(self.seen, len(outputs)):
            token = outputs[i]
            mass = self._transition()
            # A normalized background emission mixes recent empirical frequency
            # with a uniform vocabulary. Copy modes interpolate this same emission
            # with a point mass on the observed token one period ago.
            background = (0.5 * self.counts[token] / len(self.recent) + 0.5 / self.vocab_size
                          if self.recent else 1 / self.vocab_size)
            for lag in range(1, min(i, self.LAGS) + 1):
                likelihood_ratio = 1 - self.COPY
                if outputs[i - lag] == token:
                    likelihood_ratio += self.COPY / background
                mass[lag] *= likelihood_ratio
            total = sum(mass)
            self.posterior = [p / total for p in mass]
            if len(self.recent) == self.recent.maxlen:
                old = self.recent[0]
                self.counts[old] -= 1
                if not self.counts[old]:
                    del self.counts[old]
            self.recent.append(token)
            self.counts[token] += 1
        self.seen = len(outputs)

    def block(self, width):
        if not self.seen or width <= 0:
            return []
        mass = self._transition()
        scores = {}
        history = list(self.recent)
        for lag in range(1, min(self.LAGS, self.seen // 2) + 1):
            period = history[-lag:]
            candidate = tuple((period * ((width + lag - 1) // lag))[:width])
            scores[candidate] = scores.get(candidate, 0.0) + mass[lag]
        if scores:
            best = max(scores, key=scores.get)
            if scores[best] >= 0.55:
                return list(best)
        return []
