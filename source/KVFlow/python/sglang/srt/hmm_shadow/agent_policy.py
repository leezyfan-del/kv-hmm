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
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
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
    reuse_scores: dict = field(default_factory=dict)


@dataclass
class _Instance:
    updated: float
    posterior: np.ndarray | None
    distances: dict
    sparse_scores: dict
    last_agent: str
    sojourn_steps: int


class AgentReusePlanner:
    """Synchronous, single-scheduler-thread planner using only arrivals seen so far.

    Combines offline Cloned-HMM posteriors with explicit semi-Markov dwell-time
    hazards (HSMM), exponential-decay online transition adaptation, and O(k)
    incremental multi-instance reuse demand aggregation.
    """

    MAX_DURATION = 16
    ONLINE_DECAY = 0.985
    SOJOURN_DECAY = 0.98
    DISCOUNT_GAMMA = 0.75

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
        # Precompute discounted expected first-visit score per (state, agent):
        # sum_{h=1..H} gamma^(h-1) * P(first visit to a is at step h | z_t = s).
        pmf = np.empty_like(self._hit)
        pmf[0] = self._hit[0]
        if horizon > 1:
            pmf[1:] = np.maximum(0.0, self._hit[1:] - self._hit[:-1])
        discounts = self.DISCOUNT_GAMMA ** np.arange(horizon, dtype=np.float64)
        self._value_table = np.einsum("h,hsa->sa", discounts, pmf)
        # Sparse reachable agent indices per current agent to keep observe() O(k)
        # even when there are hundreds of agents across concurrent workflows.
        c = model.clones
        n_agents = len(model.agents)
        self._sparse_cols = []
        for a in range(n_agents):
            block = self._value_table[a * c : (a + 1) * c]
            cols = np.flatnonzero(block.max(axis=0) > 1e-4)
            self._sparse_cols.append(cols)
        self._dense_distances = n_agents <= 32
        self._instances = OrderedDict()
        self._confident_instances = 0
        self._agent_demand = {}
        self._agent_dist_counts = defaultdict(Counter)
        self._online_trans = defaultdict(dict)
        self._online_total = {}
        self._online_stay = defaultdict(lambda: defaultdict(float))
        self._online_leave = defaultdict(lambda: defaultdict(float))
        self._ema_step_gap = {}

    def reset(self):
        self._instances.clear()
        self._confident_instances = 0
        self._agent_demand.clear()
        self._agent_dist_counts.clear()
        self._online_trans.clear()
        self._online_total.clear()
        self._online_stay.clear()
        self._online_leave.clear()
        self._ema_step_gap.clear()

    def _unlink_instance(self, instance: _Instance):
        if instance.distances:
            self._confident_instances -= 1
        for name, val in instance.sparse_scores.items():
            updated = self._agent_demand.get(name, 0.0) - val
            if updated <= 1e-9:
                self._agent_demand.pop(name, None)
            else:
                self._agent_demand[name] = updated
        for name, dist in instance.distances.items():
            if dist <= self.horizon:
                counts = self._agent_dist_counts.get(name)
                if counts is not None:
                    left = counts.get(dist, 0) - 1
                    if left <= 0:
                        counts.pop(dist, None)
                        if not counts:
                            self._agent_dist_counts.pop(name, None)
                    else:
                        counts[dist] = left

    def _link_instance(self, instance: _Instance):
        if instance.distances:
            self._confident_instances += 1
        for name, val in instance.sparse_scores.items():
            self._agent_demand[name] = self._agent_demand.get(name, 0.0) + val
        for name, dist in instance.distances.items():
            if dist <= self.horizon:
                self._agent_dist_counts[name][dist] += 1

    def forget(self, workflow_id):
        old = self._instances.pop(workflow_id, None)
        if old is not None:
            self._unlink_instance(old)
        return old

    def agent_demand(self, agent_id: str) -> float:
        return self._agent_demand.get(agent_id, 0.0)

    def all_demands(self) -> dict:
        return self._agent_demand

    def estimated_step_gap(self, agent_id: str) -> float | None:
        return self._ema_step_gap.get(agent_id)

    def _record_online_transition(self, prev_agent: str, prev_sojourn: int, next_agent: str, gap: float):
        # Update HSMM dwell-time stay/leave counts with per-agent exponential decay.
        d = min(self.MAX_DURATION, max(1, prev_sojourn))
        stay_map = self._online_stay[prev_agent]
        leave_map = self._online_leave[prev_agent]
        stay_val = stay_map[d] * self.SOJOURN_DECAY
        leave_val = leave_map[d] * self.SOJOURN_DECAY
        if next_agent == prev_agent:
            stay_map[d] = stay_val + 1.0
            leave_map[d] = leave_val
        else:
            stay_map[d] = stay_val
            leave_map[d] = leave_val + 1.0

        # Update online transition table with per-row exponential decay.
        row = self._online_trans[prev_agent]
        decayed_total = 0.0
        for k in list(row.keys()):
            v = row[k] * self.ONLINE_DECAY
            if v < 1e-4:
                del row[k]
            else:
                row[k] = v
                decayed_total += v
        row[next_agent] = row.get(next_agent, 0.0) + 1.0
        self._online_total[prev_agent] = decayed_total + 1.0

        if 0.0 <= gap <= self.idle_seconds:
            old_gap = self._ema_step_gap.get(prev_agent)
            self._ema_step_gap[prev_agent] = gap if old_gap is None else (0.8 * old_gap + 0.2 * gap)

    def _apply_hsmm_and_online(self, agent_id: str, idx: int, sojourn_steps: int, base_next: np.ndarray) -> np.ndarray:
        adjusted = base_next.copy()
        d = min(self.MAX_DURATION, max(1, sojourn_steps))
        stay_cnt = self._online_stay.get(agent_id, {}).get(d, 0.0)
        leave_cnt = self._online_leave.get(agent_id, {}).get(d, 0.0)
        dwell_total = stay_cnt + leave_cnt
        if dwell_total >= 3.0:
            base_self = float(adjusted[idx])
            emp_self = (stay_cnt + 0.5 * base_self) / (dwell_total + 0.5)
            alpha = min(0.7, dwell_total / (dwell_total + 8.0))
            new_self = min(0.999, max(1e-6, (1.0 - alpha) * base_self + alpha * emp_self))
            rem_old = 1.0 - base_self
            if rem_old > 1e-9:
                scale = (1.0 - new_self) / rem_old
                adjusted *= scale
                adjusted[idx] = new_self

        trans_total = self._online_total.get(agent_id, 0.0)
        if trans_total >= 4.0:
            row = self._online_trans[agent_id]
            w = min(0.35, trans_total / (trans_total + 16.0))
            adjusted *= (1.0 - w)
            known_mass = 0.0
            for nxt, cnt in row.items():
                nxt_idx = self.model._ids.get(nxt)
                if nxt_idx is not None:
                    frac = cnt / trans_total
                    adjusted[nxt_idx] += w * frac
                    known_mass += frac
            # If OOV targets appeared in online transitions, renormalize known mass cleanly.
            s = float(adjusted.sum())
            if s > 0.0:
                adjusted /= s
        return adjusted

    def _merged_distances(self, graph: dict, agent_id: str | None) -> dict:
        merged = {}
        for name, counts in self._agent_dist_counts.items():
            if counts:
                merged[name] = min(counts)
        if self._dense_distances and self._confident_instances > 0:
            beyond = self.horizon + 1
            for name in self.model.agents:
                if name not in merged:
                    merged[name] = beyond
        for name, distance in graph.items():
            merged[name] = min(distance, merged.get(name, distance))
        if agent_id is not None:
            merged[agent_id] = 0
        return merged

    def _register_instance(self, workflow_id: str, inst: _Instance):
        self._instances[workflow_id] = inst
        self._link_instance(inst)
        if len(self._instances) > self.max_instances:
            _, evicted = self._instances.popitem(last=False)
            self._unlink_instance(evicted)

    def observe(self, workflow_id, agent_id, graph_distances=None, *, arrival=None):
        now = time.monotonic() if arrival is None else arrival
        while self._instances:
            oldest = next(iter(self._instances))
            if now - self._instances[oldest].updated <= self.idle_seconds:
                break
            self.forget(oldest)
        prior = self.forget(workflow_id)
        graph = dict(graph_distances or {})
        sojourn_steps = 1
        if prior is not None and agent_id is not None:
            gap = now - prior.updated
            if 0.0 <= gap <= self.idle_seconds:
                self._record_online_transition(prior.last_agent, prior.sojourn_steps, agent_id, gap)
                if prior.last_agent == agent_id:
                    sojourn_steps = min(self.MAX_DURATION, prior.sojourn_steps + 1)

        if not workflow_id or agent_id is None:
            merged = self._merged_distances(graph, agent_id)
            return DistanceDecision(merged, {}, True, None, dict(self._agent_demand))

        idx_agent = self.model._ids.get(agent_id)
        if idx_agent is None:
            # OOV agent: preserve conservative abstention until sufficient online transitions accrue.
            trans_total = self._online_total.get(agent_id, 0.0)
            if trans_total >= 3.0:
                row = self._online_trans[agent_id]
                probs = {k: v / trans_total for k, v in row.items()}
                best_p = max(probs.values(), default=0.0)
                confident = best_p >= self.confidence
                distances = {}
                if confident:
                    best_role = max(probs, key=probs.get)
                    distances[best_role] = 1
                sparse_scores = {k: p for k, p in probs.items() if p > 1e-4}
                self._register_instance(
                    workflow_id, _Instance(now, None, distances, sparse_scores, agent_id, sojourn_steps)
                )
                merged = self._merged_distances(graph, agent_id)
                return DistanceDecision(merged, probs, not confident, None, dict(self._agent_demand))
            self._register_instance(
                workflow_id, _Instance(now, None, {}, {}, agent_id, sojourn_steps)
            )
            if agent_id is not None:
                graph[agent_id] = 0
            return DistanceDecision(graph, {}, True, None, dict(self._agent_demand))

        posterior = self.model.update(prior.posterior if prior else None, agent_id)
        c = self.model.clones
        idx = idx_agent * c
        cl = slice(idx, idx + c)
        post_cl = posterior[cl]
        cdf = np.einsum("c,hca->ha", post_cl, self._hit[:, cl, :])
        raw_step1 = cdf[0].copy()
        next_vec = self._apply_hsmm_and_online(agent_id, idx_agent, sojourn_steps, cdf[0])
        cdf[0] = next_vec
        if self.horizon > 1:
            cdf[1:] = np.maximum(cdf[1:], next_vec[None, :])
        probabilities = dict(zip(self.model.agents, next_vec.tolist()))
        meta = self.model.metadata or {}
        explicit_strict = (
            self.confidence >= 0.85
            and "distance_cdf_threshold" not in meta
            and "prefetch_threshold" not in meta
        )
        prefetch_thresh = (
            self.confidence
            if explicit_strict
            else float(meta.get("prefetch_threshold", min(self.confidence, 0.35)))
        )
        dist_thresh = (
            self.confidence
            if explicit_strict
            else min(self.confidence, float(meta.get("distance_cdf_threshold", 0.22)))
        )
        trans_total = self._online_total.get(agent_id, 0.0)
        is_informative = float(next_vec.max() - next_vec.min()) > 0.02 or trans_total >= 4.0
        confident = is_informative and float(next_vec.max()) >= prefetch_thresh
        distances = {}
        if is_informative and (confident or not explicit_strict):
            reached = cdf >= dist_thresh
            any_hit = reached.any(axis=0)
            if any_hit.any():
                quantiles = np.where(any_hit, reached.argmax(axis=0) + 1, self.horizon + 1)
                if self._dense_distances:
                    distances = dict(zip(self.model.agents, quantiles.tolist()))
                else:
                    for col in np.flatnonzero(any_hit):
                        distances[self.model.agents[col]] = int(quantiles[col])

        # Always compute sparse discounted reuse scores for informative (non-terminal) states.
        sparse_scores = {}
        if is_informative:
            cols = self._sparse_cols[idx_agent]
            if len(cols):
                vals = post_cl @ self._value_table[cl, cols]
                for col, val in zip(cols.tolist(), vals.tolist()):
                    val_adj = max(0.0, float(val) + float(next_vec[col] - raw_step1[col]))
                    if val_adj >= 0.01:
                        sparse_scores[self.model.agents[col]] = val_adj
            # Boost direct next-step mass from HSMM/online adjustments.
            if trans_total >= 4.0:
                for nxt in self._online_trans[agent_id]:
                    nxt_i = self.model._ids.get(nxt)
                    if nxt_i is not None and next_vec[nxt_i] >= 0.01:
                        sparse_scores[nxt] = max(sparse_scores.get(nxt, 0.0), float(next_vec[nxt_i]))

        self._register_instance(
            workflow_id, _Instance(now, posterior, distances, sparse_scores, agent_id, sojourn_steps)
        )

        merged = self._merged_distances(graph, agent_id)
        return DistanceDecision(merged, probabilities, not confident, post_cl, dict(self._agent_demand))
