"""Cache-independent agent access HMM and first-visit distance forecasting.

Each agent can emit from multiple hidden states ("clones"). The emitting agent
is fixed for each clone, while the initial and transition probabilities are
learned across whole, separate trajectories by Baum-Welch. Terminal observations
are right-censored, so fitting never adds an edge back to the beginning.
"""

import hashlib
import json
import math
import os
import time
from collections import Counter, OrderedDict
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


def _normalize(rows):
    return rows / rows.sum(axis=-1, keepdims=True)


class AgentDistanceHMM:
    def __init__(self, agents, clones, initial, transition, metadata=None):
        self.agents = list(agents)
        if (not self.agents or not all(isinstance(a, str) and a for a in self.agents)
                or len(set(self.agents)) != len(self.agents)):
            raise ValueError("agents must be distinct nonempty strings")
        if not isinstance(clones, int) or clones < 1:
            raise ValueError("clones must be a positive integer")
        self.clones = clones
        self._ids = {a: i for i, a in enumerate(self.agents)}
        size = len(agents) * clones
        self.initial = np.asarray(initial, dtype=np.float64)
        self.transition = np.asarray(transition, dtype=np.float64)
        for table, shape in ((self.initial, (size,)), (self.transition, (size, size))):
            if (table.shape != shape or not np.isfinite(table).all() or (table <= 0).any()
                    or not np.allclose(table.sum(axis=-1), 1., atol=1e-8, rtol=1e-8)):
                raise ValueError(f"expected positive normalized probabilities of shape {shape}")
        self.metadata = {} if metadata is None else dict(metadata)

    @classmethod
    def fit(cls, sequences, clones=2, iterations=20, smoothing=0.1):
        if not isinstance(clones, int) or clones < 1 or iterations < 1:
            raise ValueError("clones and iterations must be positive integers")
        if not math.isfinite(smoothing) or smoothing <= 0:
            raise ValueError("smoothing must be positive")
        sequences = [list(seq) for seq in sequences]
        sequences = [seq for seq in sequences if seq]
        if not any(len(seq) > 1 for seq in sequences):
            raise ValueError("training needs a within-instance observed transition")
        names = {name for seq in sequences for name in seq}
        if not all(isinstance(name, str) and name for name in names):
            raise ValueError("agent IDs must be nonempty strings")
        agents = sorted(names)
        ids = {agent: i for i, agent in enumerate(agents)}
        encoded = [[ids[a] for a in seq] for seq in sequences]
        size = len(ids) * clones

        # Initialize different clones using observed preceding agents. EM is free
        # to reassign latent mass; the serving filter never uses this initializer.
        predecessors = [Counter() for _ in agents]
        for seq in encoded:
            for prev, cur in zip([-1] + seq[:-1], seq):
                predecessors[cur][prev] += 1
        assignment = [
            {prev: i % clones for i, prev in enumerate(sorted(counts, key=lambda p: (-counts[p], p)))}
            for counts in predecessors
        ]
        initial = np.full(size, smoothing / size)
        transitions = np.full((size, size), smoothing / size)
        for seq in encoded:
            path = [cur * clones + assignment[cur][prev] for prev, cur in zip([-1] + seq[:-1], seq)]
            initial[path[0]] += 1
            np.add.at(transitions, (path[:-1], path[1:]), 1)
        model = cls(agents, clones, _normalize(initial), _normalize(transitions))
        # Only the clones of the observed agent can emit at each position.
        for _ in range(iterations):
            initial.fill(smoothing / size)
            transitions.fill(smoothing / size)
            for seq in encoded:
                blocks = [slice(a * clones, (a + 1) * clones) for a in seq]
                alpha = np.empty((len(seq), clones))
                alpha[0] = _normalize(model.initial[blocks[0]])
                for t in range(1, len(seq)):
                    block = model.transition[blocks[t - 1], blocks[t]]
                    alpha[t] = _normalize(alpha[t - 1] @ block)
                beta = np.ones(clones)
                for t in range(len(seq) - 1, 0, -1):
                    block = model.transition[blocks[t - 1], blocks[t]]
                    xi = alpha[t - 1, :, None] * block * beta
                    transitions[blocks[t - 1], blocks[t]] += xi / xi.sum()
                    beta = _normalize(block @ beta)
                initial[blocks[0]] += _normalize(alpha[0] * beta)
            model.initial = _normalize(initial)
            model.transition = _normalize(transitions)
        return model

    def update(self, previous, agent):
        """Return filtered clone probabilities in a full state vector, or None on OOV."""
        idx = self._ids.get(agent)
        if idx is None:
            return None
        part = slice(idx * self.clones, (idx + 1) * self.clones)
        weights = self.initial[part] if previous is None else previous @ self.transition[:, part]
        posterior = np.zeros_like(self.initial)
        posterior[part] = _normalize(weights)
        return posterior

    def first_hit_tables(self, horizon):
        """tables[h-1, s, a] = P(first future visit to a within h steps | z_t=s)."""
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        emission = np.repeat(np.eye(len(self.agents)), self.clones, axis=0)
        tables = np.empty((horizon, len(self.initial), len(self.agents)))
        hit = np.zeros_like(emission)
        for h in range(horizon):
            hit = self.transition @ (emission + (1. - emission) * hit)
            tables[h] = np.clip(hit, 0., 1.)
        return tables

    def save(self, path, *, metadata=None):
        path = Path(path)
        data = dict(format="kvflow-agent-distance-hmm", version=1, agents=self.agents,
                    clones=self.clones, initial=self.initial.tolist(),
                    transition=self.transition.tolist(),
                    metadata=self.metadata if metadata is None else metadata)
        f = NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False)
        try:
            with f:
                json.dump(data, f, allow_nan=False)
                f.write("\n")
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        if data.get("format") != "kvflow-agent-distance-hmm" or data.get("version") != 1:
            raise ValueError("unsupported agent distance HMM")
        model = cls(data["agents"], data["clones"], data["initial"], data["transition"],
                    metadata=data.get("metadata"))
        model.file_sha256 = hashlib.sha256(raw).hexdigest()
        return model


@dataclass
class DistanceDecision:
    distances: dict
    next_probabilities: dict
    abstained: bool
    clone_posterior: np.ndarray | None = None


@dataclass
class _Instance:
    updated: float
    posterior: np.ndarray
    distances: dict


class AgentReusePlanner:
    """Synchronous, single-scheduler-thread planner using only arrivals seen so far.

    next_probabilities describes this instance. Distances are conservative
    minima of per-instance *local* steps and any supplied graph distances.
    A distance of horizon+1 denotes no confident visit inside the horizon.
    """

    def __init__(self, model, horizon=12, confidence=0.7, max_instances=256, idle_seconds=60):
        if (not 0 < confidence <= 1 or max_instances < 1 or not math.isfinite(idle_seconds)
                or idle_seconds <= 0):
            raise ValueError("invalid confidence, history capacity or idle timeout")
        self.model = model
        self.horizon = horizon
        self.confidence = confidence
        self.max_instances = max_instances
        self.idle_seconds = idle_seconds
        self._hit = model.first_hit_tables(horizon)
        self._instances = OrderedDict()

    def reset(self):
        self._instances.clear()

    def forget(self, workflow_id):
        self._instances.pop(workflow_id, None)

    def observe(self, workflow_id, agent_id, graph_distances=None, *, arrival=None):
        now = time.monotonic() if arrival is None else arrival
        while self._instances:
            oldest = next(iter(self._instances))
            if now - self._instances[oldest].updated <= self.idle_seconds:
                break
            self.forget(oldest)
        prior = self._instances.pop(workflow_id, None)
        graph = dict(graph_distances or {})
        if not workflow_id or agent_id not in self.model._ids:
            if agent_id is not None:
                graph[agent_id] = 0
            return DistanceDecision(graph, {}, True)
        posterior = self.model.update(prior.posterior if prior else None, agent_id)
        idx = self.model._ids[agent_id] * self.model.clones
        cl = slice(idx, idx + self.model.clones)
        cdf = np.einsum("c,hca->ha", posterior[cl], self._hit[:, cl, :])
        probabilities = dict(zip(self.model.agents, cdf[0].tolist()))
        confident = max(probabilities.values()) >= self.confidence
        distances = {}
        if confident:
            reached = cdf >= self.confidence
            quantiles = np.where(reached.any(axis=0), reached.argmax(axis=0) + 1, self.horizon + 1)
            distances = dict(zip(self.model.agents, quantiles.tolist()))
        self._instances[workflow_id] = _Instance(now, posterior, distances)
        if len(self._instances) > self.max_instances:
            self._instances.popitem(last=False)
        merged = {}
        for instance in self._instances.values():
            for name, distance in instance.distances.items():
                merged[name] = min(distance, merged.get(name, distance))
        for name, distance in graph.items():
            merged[name] = min(distance, merged.get(name, distance))
        merged[agent_id] = 0
        return DistanceDecision(merged, probabilities, not confident, posterior[cl])
