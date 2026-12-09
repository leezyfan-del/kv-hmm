"""Discrete HMM for completed requests. Only NumPy is required offline.

Given a phase, the matched prefix, output length bucket, termination type and
arrival gap bucket have independent categorical emissions. This avoids a large
joint observation vocabulary. The first observation uses the initial prior.
"""

from __future__ import annotations

import json
import math
import os
from bisect import bisect_left
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


UNKNOWN_PREFIX = "<unknown>"
MISS_PREFIX = "<miss>"
_UNKNOWN_STOP = "<unknown>"
_OUTPUT_LIMITS = (0, 16, 64, 256)
_GAP_LIMITS = (0.1, 1.0, 10.0, 60.0)


@dataclass(frozen=True)
class Observation:
    prefix: str
    output_tokens: int
    stop_reason: str
    gap_seconds: float | None

    def __post_init__(self):
        if not isinstance(self.prefix, str) or not self.prefix:
            raise ValueError("prefix must be a non-empty string")
        if not isinstance(self.stop_reason, str):
            raise ValueError("stop_reason must be a string")
        if not isinstance(self.output_tokens, (int, np.integer)) or self.output_tokens < 0:
            raise ValueError("output_tokens must be a non-negative integer")
        if self.gap_seconds is not None and (
            not math.isfinite(self.gap_seconds) or self.gap_seconds < 0
        ):
            raise ValueError("gap_seconds must be finite and non-negative")


def _samples(sequences):
    samples = [list(sequence) for sequence in sequences]
    samples = [sequence for sequence in samples if sequence]
    if not samples:
        raise ValueError("training requires at least one non-empty workflow")
    return samples


def _prefixes(sequences):
    vocabulary = {obs.prefix for sequence in sequences for obs in sequence}
    reserved = [UNKNOWN_PREFIX, MISS_PREFIX]
    return reserved + sorted(vocabulary.difference(reserved))


def _widths(prefixes, stops):
    return (len(prefixes), len(_OUTPUT_LIMITS) + 1, len(stops), len(_GAP_LIMITS) + 2)


def _normalize(weights):
    return weights / weights.sum(axis=-1, keepdims=True)


def _probabilities(values, shape):
    values = np.asarray(values, dtype=np.float64)
    if (
        values.shape != shape
        or not np.isfinite(values).all()
        or not (values > 0).all()
        or not np.allclose(values.sum(axis=-1), 1.0, atol=1e-8, rtol=1e-8)
    ):
        raise ValueError(f"expected positive normalized probabilities with shape {shape}")
    return values


class DiscreteHMM:
    FORMAT_VERSION = 1

    def __init__(self, prefixes, stop_reasons, initial, transition, emissions, metadata=None):
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        self.metadata = {} if metadata is None else dict(metadata)
        self.prefixes = list(prefixes)
        self.stop_reasons = list(stop_reasons)
        for vocabulary in (self.prefixes, self.stop_reasons):
            valid_names = all(isinstance(name, str) for name in vocabulary)
            if not valid_names or len(set(vocabulary)) != len(vocabulary):
                raise ValueError("invalid categorical vocabulary")
        if (
            self.prefixes[:2] != [UNKNOWN_PREFIX, MISS_PREFIX]
            or self.stop_reasons[:1] != [_UNKNOWN_STOP]
        ):
            raise ValueError("model is missing reserved categories")
        self._prefix_ids = {name: i for i, name in enumerate(self.prefixes)}
        self._stop_ids = {name: i for i, name in enumerate(self.stop_reasons)}
        self.n_states = len(initial)
        if self.n_states < 1 or len(emissions) != 4:
            raise ValueError("invalid number of states or observation features")
        self.initial = _probabilities(initial, (self.n_states,))
        self.transition = _probabilities(transition, (self.n_states, self.n_states))
        self.emissions = [
            _probabilities(values, (self.n_states, width))
            for values, width in zip(emissions, _widths(self.prefixes, self.stop_reasons))
        ]

    def _encode(self, obs):
        # Gap category 0 is missing, including the start of a workflow.
        gap = 0 if obs.gap_seconds is None else 1 + bisect_left(_GAP_LIMITS, obs.gap_seconds)
        return (
            self._prefix_ids.get(obs.prefix, 0),
            bisect_left(_OUTPUT_LIMITS, obs.output_tokens),
            self._stop_ids.get(obs.stop_reason, 0),
            gap,
        )

    def update(self, previous, obs: Observation):
        """Return P(z_t | o_1 ... o_t) using only this workflow's posterior."""
        prior = self.initial if previous is None else np.asarray(previous) @ self.transition
        log_weights = np.log(prior)
        for table, symbol in zip(self.emissions, self._encode(obs)):
            log_weights += np.log(table[:, symbol])
        return _normalize(np.exp(log_weights - log_weights.max()))

    def predict(self, posterior):
        """Return P(prefix at t+1 | o_1 ... o_t), including miss and OOV mass."""
        probabilities = (np.asarray(posterior) @ self.transition) @ self.emissions[0]
        return dict(zip(self.prefixes, probabilities.tolist()))

    @classmethod
    def fit(cls, sequences, n_states=3, iterations=40, seed=0, smoothing=0.1):
        """Baum-Welch with a per-cell pseudocount and an independent prior per workflow."""
        if n_states < 1 or iterations < 1 or not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("training requires positive states, iterations and smoothing")
        samples = _samples(sequences)
        prefixes = _prefixes(samples)
        stops = {obs.stop_reason for sequence in samples for obs in sequence}
        stops = [_UNKNOWN_STOP] + sorted(stops - {_UNKNOWN_STOP})
        rng = np.random.default_rng(seed)
        widths = _widths(prefixes, stops)
        model = cls(
            prefixes,
            stops,
            rng.dirichlet(np.ones(n_states)),
            rng.dirichlet(np.ones(n_states), size=n_states),
            [np.full((n_states, width), 1.0 / width) for width in widths],
        )
        encoded = [
            np.array([model._encode(obs) for obs in sequence]) for sequence in samples
        ]
        # Perturb corpus marginals to break symmetry. Uniform random rows would
        # turn constant features (e.g. a single stop reason) into spurious phase cues.
        all_symbols = np.concatenate(encoded)
        for column, width in enumerate(widths):
            marginal = np.bincount(all_symbols[:, column], minlength=width) + smoothing
            perturbation = rng.lognormal(size=(n_states, width))
            model.emissions[column] = _normalize(marginal * perturbation)
        for _ in range(iterations):
            initial = np.full_like(model.initial, smoothing)
            transitions = np.full_like(model.transition, smoothing)
            emissions = [np.full_like(table, smoothing) for table in model.emissions]
            for symbols in encoded:
                gamma, xi_sum = model._expectations(symbols)
                initial += gamma[0]
                transitions += xi_sum
                for column, counts in enumerate(emissions):
                    np.add.at(counts.T, symbols[:, column], gamma)
            model.initial = _normalize(initial)
            model.transition = _normalize(transitions)
            model.emissions = [_normalize(table) for table in emissions]
        return model

    def _expectations(self, symbols):
        log_likelihood = np.zeros((len(symbols), self.n_states))
        for column, table in enumerate(self.emissions):
            log_likelihood += np.log(table[:, symbols[:, column]].T)
        likelihood = np.exp(log_likelihood - log_likelihood.max(axis=1, keepdims=True))

        alpha = np.empty_like(likelihood)
        scales = np.empty(len(alpha))
        prior = self.initial
        for t, emission in enumerate(likelihood):
            weights = prior * emission
            scales[t] = weights.sum()
            alpha[t] = weights / scales[t]
            prior = alpha[t] @ self.transition

        beta = np.ones_like(alpha)
        for t in range(len(beta) - 2, -1, -1):
            beta[t] = self.transition @ (likelihood[t + 1] * beta[t + 1]) / scales[t + 1]
        gamma = _normalize(alpha * beta)
        # Sum the pairwise posteriors without allocating T x K x K.
        next_factors = likelihood[1:] * beta[1:] / scales[1:, None]
        transitions = self.transition * (alpha[:-1].T @ next_factors)
        return gamma, transitions

    def save(self, path, *, metadata=None):
        """Publish a complete JSON model, including its observation schema version."""
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("metadata must be a JSON object")
        data = {
            "metadata": self.metadata if metadata is None else metadata,
            "format": "kvflow-shadow-hmm",
            "version": self.FORMAT_VERSION,
            "prefixes": self.prefixes,
            "stop_reasons": self.stop_reasons,
            "initial": self.initial.tolist(),
            "transition": self.transition.tolist(),
            "emissions": [table.tolist() for table in self.emissions],
        }
        path = Path(path)
        file = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        temporary = Path(file.name)
        try:
            with file:
                json.dump(data, file, allow_nan=False)
                file.write("\n")
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        return cls.loads(Path(path).read_bytes())

    @classmethod
    def loads(cls, payload):
        """Load the same immutable bytes used for a model provenance hash."""
        data = json.loads(payload)
        if (
            not isinstance(data, dict)
            or data.get("format") != "kvflow-shadow-hmm"
            or data.get("version") != cls.FORMAT_VERSION
        ):
            raise ValueError("unsupported shadow HMM file format")
        return cls(
            data["prefixes"], data["stop_reasons"], data["initial"],
            data["transition"], data["emissions"],
            metadata=data.get("metadata"),
        )


class PrefixMarkov:
    """First-order prefix baseline. An unseen source backs off to the train marginal."""

    def __init__(self, prefixes, counts, marginal, smoothing):
        self.prefixes = prefixes
        self._counts = counts
        self._marginal = marginal
        self._smoothing = smoothing

    @classmethod
    def fit(cls, sequences, smoothing=0.1):
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be finite and positive")
        samples = _samples(sequences)
        counts = defaultdict(Counter)
        marginal = Counter()
        for sequence in samples:
            marginal.update(obs.prefix for obs in sequence)
            for current, following in zip(sequence, sequence[1:]):
                counts[current.prefix][following.prefix] += 1
        return cls(_prefixes(samples), counts, marginal, smoothing)

    def predict(self, current_prefix):
        return self._distribution(self._counts.get(current_prefix, self._marginal))

    def _distribution(self, counts):
        total = sum(counts.values()) + len(self.prefixes) * self._smoothing
        return {prefix: (counts[prefix] + self._smoothing) / total for prefix in self.prefixes}


class SecondOrderPrefixMarkov:
    """Predict using the previous two prefixes, backing off to the first-order row."""

    def __init__(self, first_order, pair_counts):
        self.first_order = first_order
        self.prefixes = first_order.prefixes
        self._pair_counts = pair_counts

    @classmethod
    def fit(cls, sequences, smoothing=0.1):
        samples = _samples(sequences)
        first_order = PrefixMarkov.fit(samples, smoothing=smoothing)
        pair_counts = defaultdict(Counter)
        for sequence in samples:
            for t in range(2, len(sequence)):
                context = (sequence[t - 2].prefix, sequence[t - 1].prefix)
                pair_counts[context][sequence[t].prefix] += 1
        return cls(first_order, pair_counts)

    def predict(self, previous_prefix, current_prefix):
        counts = self._pair_counts.get((previous_prefix, current_prefix))
        if counts is None:
            return self.first_order.predict(current_prefix)
        return self.first_order._distribution(counts)
