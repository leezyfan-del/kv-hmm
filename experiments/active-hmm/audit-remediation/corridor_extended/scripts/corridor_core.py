#!/usr/bin/env python3
"""Shared core library for the extended shared-corridor study.

Provides:
  - Protocol A (original eval_corridor_stress.py generator) and
    Protocol B (strictly paired uniform-branch symmetric-noise generator)
  - Mixed-length generators (distinct SharedTool_1..L and repeated SharedTool)
  - Fast exact trajectory-aggregated Baum-Welch EM for Cloned HMM with 7 init modes
  - Exact sparse Markov-k (with configurable backoff, BOS, Laplace smoothing)
  - Variable-Order Markov (VOM / longest-matched-context backoff with smoothing)
  - Last Non-Shared Role rule baseline
  - Exact population-level metrics, multiclass Brier, NLL, Top-1, mutual information
  - First-hitting time recursion and brute-force path enumeration verifier
  - Paired bootstrap 95% confidence intervals
"""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import importlib.util
import math
from pathlib import Path
import random
import sys
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

# Locate runtime agent_policy.py without importing full sglang
AP_CANDIDATES = [
    Path("/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py"),
    Path(__file__).resolve().parents[4] / "runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py",
]


def load_runtime_agent_policy():
    ap_path = next((p for p in AP_CANDIDATES if p.is_file()), None)
    if ap_path is None:
        raise FileNotFoundError(f"Could not find agent_policy.py in {AP_CANDIDATES}")
    spec = importlib.util.spec_from_file_location("runtime_agent_policy", ap_path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["runtime_agent_policy"] = mod
    spec.loader.exec_module(mod)
    return mod, ap_path


# =============================================================================
# 1. Data Generation (Protocol A, Protocol B, Mixed-Length)
# =============================================================================

def branch_names(n_branches: int) -> List[str]:
    base = ["Macro", "Valuation", "Credit", "Accounting", "Risk", "Legal", "Ops", "Tax"]
    if n_branches <= len(base):
        return base[:n_branches]
    return [f"Domain{i}" for i in range(n_branches)]


def sample_paired_branch_events(
    n_train: int,
    n_test: int,
    n_branches: int = 4,
    correct_prob: float = 0.9,
    seed: int = 0,
    n_val: int = 0,
) -> Dict[str, List[Tuple[int, int]]]:
    """Sample paired (entry_branch, exit_branch) tuples BEFORE choosing L.

    Guarantees identical entry branches, exit branches, noise events, and
    train/val/test splits across all corridor lengths L for a given data seed.
    """
    rng = np.random.default_rng(seed)
    wrong_prob = (1.0 - correct_prob) / max(1, n_branches - 1)

    def draw(n: int) -> List[Tuple[int, int]]:
        entries = rng.integers(0, n_branches, size=n)
        exits = np.empty(n, dtype=np.int64)
        u = rng.random(size=n)
        for i in range(n):
            b = int(entries[i])
            if u[i] < correct_prob or n_branches == 1:
                exits[i] = b
            else:
                # Uniform over j != b
                rem = (u[i] - correct_prob) / (1.0 - correct_prob)
                off = min(n_branches - 2, int(rem * (n_branches - 1)))
                exits[i] = off if off < b else off + 1
        return [(int(entries[i]), int(exits[i])) for i in range(n)]

    return {
        "train": draw(n_train),
        "val": draw(n_val) if n_val > 0 else [],
        "test": draw(n_test),
    }


def materialize_protocol_b(
    events: Dict[str, List[Tuple[int, int]]],
    corridor_len: int,
    n_branches: int = 4,
    repeated_shared: bool = False,
) -> Dict[str, object]:
    """Convert paired (entry, exit) events into full workflow trajectories of length L.

    Protocol B: B_i -> SharedTool_1 -> ... -> SharedTool_L -> Y_j -> Summary_j
    (or B_i -> SharedTool x L -> Y_j -> Summary_j when repeated_shared=True).
    """
    domains = branch_names(n_branches)
    if repeated_shared:
        shared = ["SharedTool"] * corridor_len
        exit_role = "SharedTool"
    else:
        shared = [f"SharedTool_{i+1}" for i in range(corridor_len)]
        exit_role = shared[-1]

    def build(pairs: List[Tuple[int, int]]) -> List[List[str]]:
        return [
            [f"Planner_{domains[b]}"] + list(shared) + [f"Analyst_{domains[y]}", f"Summary_{domains[y]}"]
            for b, y in pairs
        ]

    train = build(events["train"])
    val = build(events["val"])
    test = build(events["test"])
    # Vocab built strictly from train (never inspecting test)
    train_vocab = sorted({a for s in train for a in s})
    full_vocab = sorted(
        [f"Planner_{d}" for d in domains]
        + (["SharedTool"] if repeated_shared else [f"SharedTool_{i+1}" for i in range(corridor_len)])
        + [f"Analyst_{d}" for d in domains]
        + [f"Summary_{d}" for d in domains]
    )
    return {
        "train": train,
        "val": val,
        "test": test,
        "train_vocab": train_vocab,
        "full_vocab": full_vocab,
        "domains": domains,
        "exit_role": exit_role,
        "exit_pos": corridor_len,  # 0-indexed position of the last shared role before Analyst_j
        "corridor_len": corridor_len,
        "n_branches": n_branches,
        "events": events,
    }


def generate_protocol_a(
    corridor_len: int,
    n_branches: int = 4,
    n_train: int = 60,
    n_test: int = 40,
    noise: float = 0.05,
    seed: int = 2025,
    paired_seed: bool = False,
) -> Dict[str, object]:
    """Protocol A: original eval_corridor_stress.py data generator (asymmetric (b+1)%B noise)."""
    eff_seed = seed if paired_seed else (seed + corridor_len * 37)
    rng = random.Random(eff_seed)
    domains = branch_names(n_branches)
    shared = [f"SharedTool_{i+1}" for i in range(corridor_len)]

    def sample_pair():
        b = rng.randrange(n_branches)
        y = b if rng.random() >= noise else (b + 1) % n_branches
        return b, y

    tr_ev = [sample_pair() for _ in range(n_train)]
    te_ev = [sample_pair() for _ in range(n_test)]
    train = [[f"Planner_{domains[b]}"] + shared + [f"Analyst_{domains[y]}", f"Summary_{domains[y]}"] for b, y in tr_ev]
    test = [[f"Planner_{domains[b]}"] + shared + [f"Analyst_{domains[y]}", f"Summary_{domains[y]}"] for b, y in te_ev]
    train_vocab = sorted({a for s in train for a in s})
    return {
        "train": train,
        "val": [],
        "test": test,
        "train_vocab": train_vocab,
        "full_vocab": sorted({a for s in train + test for a in s}),
        "domains": domains,
        "exit_role": shared[-1],
        "exit_pos": corridor_len,
        "corridor_len": corridor_len,
        "n_branches": n_branches,
        "events": {"train": tr_ev, "val": [], "test": te_ev},
    }


def protocol_b_true_Q(n_branches: int = 4, correct_prob: float = 0.9) -> np.ndarray:
    """True entry->exit conditional matrix Q_{ij} = P(Y=j | B=i)."""
    wrong = (1.0 - correct_prob) / max(1, n_branches - 1)
    Q = np.full((n_branches, n_branches), wrong, dtype=np.float64)
    np.fill_diagonal(Q, correct_prob)
    return Q


# =============================================================================
# 2. Fast Exact Trajectory-Aggregated Cloned HMM & EM Engine
# =============================================================================

@dataclass
class ClonedHMMModel:
    agents: List[str]
    clones: int
    initial: np.ndarray        # shape (|A|*c,)
    transition: np.ndarray     # shape (|A|*c, |A|*c)
    train_ll: float = 0.0
    ll_history: Optional[List[float]] = None
    iters_run: int = 0
    converged: bool = False
    _ids: Dict[str, int] = None

    def __post_init__(self):
        self._ids = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.size = self.n_agents * self.clones

    def update(self, previous: Optional[np.ndarray], agent: str) -> Optional[np.ndarray]:
        """Exact online forward filtering. Returns full posterior vector (size,) or None if OOV."""
        idx = self._ids.get(agent)
        if idx is None:
            return None
        c = self.clones
        part = slice(idx * c, (idx + 1) * c)
        if previous is None:
            weights = self.initial[part]
        else:
            # Exploiting block sparsity: previous is only non-zero on previous agent's block,
            # though full dot product or slice gives identical result.
            weights = previous @ self.transition[:, part]
        s = float(weights.sum())
        posterior = np.zeros(self.size, dtype=np.float64)
        if s > 0.0:
            posterior[part] = weights / s
        else:
            posterior[part] = 1.0 / c
        return posterior

    def update_block(self, prev_agent_idx: Optional[int], prev_block: Optional[np.ndarray], agent_idx: int) -> np.ndarray:
        """O(c^2) block-only exact forward filtering for fast runtime benchmarking."""
        c = self.clones
        s_cur = slice(agent_idx * c, (agent_idx + 1) * c)
        if prev_block is None or prev_agent_idx is None:
            w = self.initial[s_cur]
        else:
            s_prev = slice(prev_agent_idx * c, (prev_agent_idx + 1) * c)
            w = prev_block @ self.transition[s_prev, s_cur]
        tot = float(w.sum())
        return (w / tot) if tot > 0.0 else np.full(c, 1.0 / c)

    def predict_next_from_block(self, agent_idx: int, post_block: np.ndarray) -> np.ndarray:
        """Return next-role probability vector of shape (|A|,) from O(c * |A| * c) block slice."""
        c = self.clones
        s_cur = slice(agent_idx * c, (agent_idx + 1) * c)
        nxt_state = post_block @ self.transition[s_cur, :]
        return nxt_state.reshape(self.n_agents, c).sum(axis=1)

    def predict_next(self, posterior: np.ndarray) -> np.ndarray:
        """Return next-role probability vector of shape (|A|,)."""
        return (posterior @ self.transition).reshape(self.n_agents, self.clones).sum(axis=1)

    def first_hit_tables(self, horizon: int) -> np.ndarray:
        """Exact first-hitting CDF tables[h-1, s, a] = P(Delta_a <= h | Z_t = s)."""
        emission = np.repeat(np.eye(self.n_agents, dtype=np.float64), self.clones, axis=0)
        tables = np.empty((horizon, self.size, self.n_agents), dtype=np.float64)
        hit = np.zeros_like(emission)
        for h in range(horizon):
            hit = self.transition @ (emission + (1.0 - emission) * hit)
            tables[h] = np.clip(hit, 0.0, 1.0)
        return tables

    def sequence_log_likelihood(self, encoded_weighted: List[Tuple[Tuple[int, ...], int]]) -> float:
        """Exact total log-likelihood sum_n log P(O^(n)_{0:T-1} | theta) including t=0."""
        c = self.clones
        total_ll = 0.0
        for seq, weight in encoded_weighted:
            a0 = seq[0]
            alpha = self.initial[a0 * c : (a0 + 1) * c].copy()
            s0 = float(alpha.sum())
            if s0 <= 0.0:
                return -1e18
            seq_ll = math.log(s0)
            alpha /= s0
            for t in range(1, len(seq)):
                ap, ac = seq[t - 1], seq[t]
                block = self.transition[ap * c : (ap + 1) * c, ac * c : (ac + 1) * c]
                alpha = alpha @ block
                st = float(alpha.sum())
                if st <= 0.0:
                    return -1e18
                seq_ll += math.log(st)
                alpha /= st
            total_ll += weight * seq_ll
        return total_ll

    def exit_conditional_matrix(self, domains: List[str], shared_seq: List[str]) -> np.ndarray:
        """Compute exact model-induced Q_hat[i, j] = P_model(Y=j | B=i, Shared_1..L)."""
        B = len(domains)
        Q_hat = np.zeros((B, B), dtype=np.float64)
        analyst_ids = [self._ids.get(f"Analyst_{d}", -1) for d in domains]
        for i, d in enumerate(domains):
            p_idx = self._ids.get(f"Planner_{d}")
            if p_idx is None:
                Q_hat[i] = 1.0 / B
                continue
            post_b = self.update_block(None, None, p_idx)
            cur_idx = p_idx
            ok = True
            for role in shared_seq:
                r_idx = self._ids.get(role)
                if r_idx is None:
                    ok = False
                    break
                post_b = self.update_block(cur_idx, post_b, r_idx)
                cur_idx = r_idx
            if not ok:
                Q_hat[i] = 1.0 / B
                continue
            nxt = self.predict_next_from_block(cur_idx, post_b)
            for j, aid in enumerate(analyst_ids):
                if aid >= 0:
                    Q_hat[i, j] = float(nxt[aid])
        return Q_hat

    def exit_full_next_matrix(self, domains: List[str], shared_seq: List[str]) -> np.ndarray:
        """Return full (B, |A|) next-role probability matrix at corridor exit for each branch B_i."""
        B = len(domains)
        out = np.zeros((B, self.n_agents), dtype=np.float64)
        for i, d in enumerate(domains):
            p_idx = self._ids.get(f"Planner_{d}")
            if p_idx is None:
                out[i] = 1.0 / self.n_agents
                continue
            post_b = self.update_block(None, None, p_idx)
            cur_idx = p_idx
            for role in shared_seq:
                r_idx = self._ids.get(role)
                if r_idx is None:
                    out[i] = 1.0 / self.n_agents
                    cur_idx = -1
                    break
                post_b = self.update_block(cur_idx, post_b, r_idx)
                cur_idx = r_idx
            if cur_idx >= 0:
                out[i] = self.predict_next_from_block(cur_idx, post_b)
        return out


def _aggregate_sequences(sequences: Sequence[Sequence[str]], ids: Dict[str, int]) -> List[Tuple[Tuple[int, ...], int]]:
    counts = Counter(tuple(ids[a] for a in seq) for seq in sequences if seq)
    return list(counts.items())


def _init_parameters(
    init_mode: str,
    encoded_weighted: List[Tuple[Tuple[int, ...], int]],
    n_agents: int,
    clones: int,
    smoothing: float,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """Seven distinct initialization schemes for Experiment 3:
      A: 'predecessor_det'    - original agent_policy.py deterministic predecessor assignment
      B: 'symmetric'          - exact uniform/symmetric initialization across clones
      C: 'uniform_rand'       - independent Uniform(0,1) normalized per row
      D: 'dirichlet_1.0'      - row-wise Dirichlet(1.0)
      E: 'dirichlet_0.1'      - row-wise Dirichlet(0.1)
      F: 'dirichlet_0.01'     - row-wise Dirichlet(0.01)
      G: 'predecessor_jitter' - predecessor assignment + small random perturbation
    """
    size = n_agents * clones

    def _norm(x):
        return x / x.sum(axis=-1, keepdims=True)

    if init_mode == "symmetric":
        init = np.full(size, 1.0 / size, dtype=np.float64)
        trans = np.full((size, size), 1.0 / size, dtype=np.float64)
        return init, trans

    if init_mode == "uniform_rand":
        init = _norm(rng.random(size) + 1e-6)
        trans = _norm(rng.random((size, size)) + 1e-6)
        return init, trans

    if init_mode.startswith("dirichlet_"):
        alpha_val = float(init_mode.split("_")[1])
        # Clip away exact zeros when alpha is very small (0.01) for numerical stability
        init = _norm(np.maximum(1e-12, rng.dirichlet(np.full(size, alpha_val))))
        trans = _norm(np.maximum(1e-12, rng.dirichlet(np.full(size, alpha_val), size=size)))
        return init, trans

    if init_mode in ("predecessor_det", "predecessor_jitter"):
        predecessors = [Counter() for _ in range(n_agents)]
        for seq, w in encoded_weighted:
            prev = -1
            for cur in seq:
                predecessors[cur][prev] += w
                prev = cur
        assignment = [
            {prev: i % clones for i, prev in enumerate(sorted(counts, key=lambda p: (-counts[p], p)))}
            for counts in predecessors
        ]
        initial = np.full(size, smoothing / size, dtype=np.float64)
        transitions = np.full((size, size), smoothing / size, dtype=np.float64)
        for seq, w in encoded_weighted:
            prev = -1
            path = []
            for cur in seq:
                path.append(cur * clones + assignment[cur][prev])
                prev = cur
            initial[path[0]] += w
            for p_s, c_s in zip(path[:-1], path[1:]):
                transitions[p_s, c_s] += w
        if init_mode == "predecessor_jitter":
            initial = initial + rng.uniform(0.0, 0.25 * (smoothing / size + 0.05), size=size)
            transitions = transitions + rng.uniform(0.0, 0.25 * (smoothing / size + 0.05), size=(size, size))
        return _norm(initial), _norm(transitions)

    raise ValueError(f"Unknown init_mode: {init_mode}")


def fit_cloned_hmm_single(
    sequences: Sequence[Sequence[str]],
    agents: Sequence[str],
    clones: int = 4,
    iterations: int = 150,
    smoothing: float = 0.05,
    init_mode: str = "dirichlet_1.0",
    init_seed: int = 0,
    tol: float = 1e-7,
    record_curve: bool = False,
) -> ClonedHMMModel:
    """Single-restart exact Baum-Welch EM using trajectory-count aggregation.

    Note on smoothing: adds `smoothing / size` additive pseudocount in the M-step
    (MAP-EM with weak symmetric Dirichlet prior alpha_prior = 1 + smoothing/size).
    """
    agents = list(agents)
    ids = {a: i for i, a in enumerate(agents)}
    n_agents = len(agents)
    size = n_agents * clones
    encoded_weighted = _aggregate_sequences(sequences, ids)
    rng = np.random.default_rng(init_seed)

    init, trans = _init_parameters(init_mode, encoded_weighted, n_agents, clones, smoothing, rng)
    model = ClonedHMMModel(agents, clones, init, trans)

    c = clones
    pseudo = smoothing / size
    ll_hist: List[float] = []
    prev_ll = -1e18
    converged = False
    iters_run = 0

    for it in range(1, iterations + 1):
        iters_run = it
        initial_acc = np.full(size, pseudo, dtype=np.float64)
        trans_acc = np.full((size, size), pseudo, dtype=np.float64)
        cur_ll = 0.0

        for seq, weight in encoded_weighted:
            T = len(seq)
            alpha = np.empty((T, c), dtype=np.float64)
            a0 = seq[0]
            v0 = model.initial[a0 * c : (a0 + 1) * c]
            s0 = float(v0.sum())
            if s0 <= 0.0:
                alpha[0] = 1.0 / c
                seq_ll = -50.0
            else:
                alpha[0] = v0 / s0
                seq_ll = math.log(s0)
            for t in range(1, T):
                ap, ac = seq[t - 1], seq[t]
                block = model.transition[ap * c : (ap + 1) * c, ac * c : (ac + 1) * c]
                vt = alpha[t - 1] @ block
                st = float(vt.sum())
                if st <= 0.0:
                    alpha[t] = 1.0 / c
                    seq_ll += -50.0
                else:
                    alpha[t] = vt / st
                    seq_ll += math.log(st)
            cur_ll += weight * seq_ll

            beta = np.ones(c, dtype=np.float64)
            for t in range(T - 1, 0, -1):
                ap, ac = seq[t - 1], seq[t]
                sp = slice(ap * c, (ap + 1) * c)
                sc = slice(ac * c, (ac + 1) * c)
                block = model.transition[sp, sc]
                xi = alpha[t - 1, :, None] * block * beta[None, :]
                xs = float(xi.sum())
                if xs > 0.0:
                    trans_acc[sp, sc] += (weight / xs) * xi
                bt = block @ beta
                bs = float(bt.sum())
                beta = (bt / bs) if bs > 0.0 else np.ones(c, dtype=np.float64)
            g0 = alpha[0] * beta
            gs = float(g0.sum())
            if gs > 0.0:
                initial_acc[a0 * c : (a0 + 1) * c] += (weight / gs) * g0

        model.initial = initial_acc / initial_acc.sum()
        model.transition = trans_acc / trans_acc.sum(axis=-1, keepdims=True)
        if record_curve:
            ll_hist.append(cur_ll)
        if it > 5 and abs(cur_ll - prev_ll) < tol * max(1.0, abs(cur_ll)):
            converged = True
            break
        prev_ll = cur_ll

    model.train_ll = model.sequence_log_likelihood(encoded_weighted)
    model.ll_history = ll_hist if record_curve else None
    model.iters_run = iters_run
    model.converged = converged
    return model


def fit_cloned_hmm_restarts(
    sequences: Sequence[Sequence[str]],
    agents: Sequence[str],
    clones: int = 4,
    iterations: int = 150,
    restarts: int = 10,
    smoothing: float = 0.05,
    init_mode: str = "dirichlet_1.0",
    base_init_seed: int = 0,
    tol: float = 1e-7,
    val_sequences: Optional[Sequence[Sequence[str]]] = None,
    record_curve: bool = False,
) -> Tuple[ClonedHMMModel, List[ClonedHMMModel]]:
    """Run R independent restarts and select strictly by train LL (or val LL if provided)."""
    models: List[ClonedHMMModel] = []
    val_encoded = None
    if val_sequences:
        ids = {a: i for i, a in enumerate(agents)}
        # Only score val trajectories whose symbols exist in train vocab
        valid_val = [s for s in val_sequences if all(a in ids for a in s)]
        val_encoded = _aggregate_sequences(valid_val, ids)

    best_model = None
    best_score = -1e18
    for r in range(restarts):
        m = fit_cloned_hmm_single(
            sequences, agents, clones=clones, iterations=iterations,
            smoothing=smoothing, init_mode=init_mode,
            init_seed=base_init_seed + r * 1009, tol=tol, record_curve=record_curve,
        )
        models.append(m)
        score = m.sequence_log_likelihood(val_encoded) if val_encoded is not None else m.train_ll
        if score > best_score:
            best_score = score
            best_model = m
    return best_model, models


# =============================================================================
# 3. Sparse Markov-k, Variable-Order Markov (VOM), and Last Non-Shared Rule
# =============================================================================

BOS = "<BOS>"


class SparseMarkovModel:
    """Sparse k-th order Markov model with BOS padding, backoff, and optional Laplace smoothing.

    Only stores contexts actually observed in training (never allocates |A|^k arrays).
    """

    def __init__(
        self,
        order: int,
        agents: Sequence[str],
        smoothing: float = 0.0,
        use_bos: bool = True,
        backoff: bool = True,
    ):
        self.order = order
        self.agents = list(agents)
        self._ids = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.smoothing = float(smoothing)
        self.use_bos = use_bos
        self.backoff = backoff
        # tables[m][ctx_tuple] = Counter({next_agent: count}) for m in 1..order
        self.tables: Dict[int, Dict[Tuple[str, ...], Counter]] = {m: defaultdict(Counter) for m in range(1, order + 1)}
        self.unigram: Counter = Counter()
        self.total_unigram: int = 0

    def fit(self, sequences: Sequence[Sequence[str]]) -> "SparseMarkovModel":
        for seq in sequences:
            padded = ([BOS] * (self.order - 1) + list(seq)) if self.use_bos else list(seq)
            offset = (self.order - 1) if self.use_bos else 0
            for i in range(len(seq) - 1):
                nxt = seq[i + 1]
                self.unigram[nxt] += 1
                self.total_unigram += 1
                pos = i + offset
                max_m = min(self.order, pos + 1)
                for m in range(1, max_m + 1):
                    ctx = tuple(padded[pos - m + 1 : pos + 1])
                    self.tables[m][ctx][nxt] += 1
        return self

    def predict_next_vec(self, history: Sequence[str]) -> np.ndarray:
        """Predict next-role probability vector of shape (|A|,) given observed history O_{0:t}."""
        padded = ([BOS] * (self.order - 1) + list(history)) if self.use_bos else list(history)
        cnt = None
        if self.backoff:
            for m in range(min(self.order, len(padded)), 0, -1):
                ctx = tuple(padded[-m:])
                if ctx in self.tables[m]:
                    cnt = self.tables[m][ctx]
                    break
        else:
            m = min(self.order, len(padded))
            if m >= 1:
                ctx = tuple(padded[-m:])
                cnt = self.tables[m].get(ctx)

        vec = np.full(self.n_agents, self.smoothing, dtype=np.float64)
        if cnt is not None:
            for a, c in cnt.items():
                idx = self._ids.get(a)
                if idx is not None:
                    vec[idx] += c
        elif self.total_unigram > 0:
            for a, c in self.unigram.items():
                idx = self._ids.get(a)
                if idx is not None:
                    vec[idx] += c
        s = float(vec.sum())
        if s > 0.0:
            vec /= s
        else:
            vec[:] = 1.0 / self.n_agents
        return vec

    def num_contexts(self) -> int:
        return sum(len(tbl) for tbl in self.tables.values())

    def num_nonzero_transitions(self) -> int:
        return sum(len(cnt) for tbl in self.tables.values() for cnt in tbl.values())

    def max_order_contexts(self) -> int:
        return len(self.tables[self.order])


class VariableOrderMarkovModel:
    """Variable-Order Markov (VOM) using longest observed suffix up to max_order with min_count backoff."""

    def __init__(self, max_order: int, agents: Sequence[str], min_count: int = 1, smoothing: float = 0.05):
        self.max_order = max_order
        self.agents = list(agents)
        self._ids = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.min_count = min_count
        self.smoothing = smoothing
        self.tables: Dict[int, Dict[Tuple[str, ...], Counter]] = {}
        self.unigram: Counter = Counter()

    def fit(self, sequences: Sequence[Sequence[str]]) -> "VariableOrderMarkovModel":
        for seq in sequences:
            for i in range(len(seq) - 1):
                nxt = seq[i + 1]
                self.unigram[nxt] += 1
                max_m = min(self.max_order, i + 1)
                for m in range(1, max_m + 1):
                    ctx = tuple(seq[i - m + 1 : i + 1])
                    if m not in self.tables:
                        self.tables[m] = defaultdict(Counter)
                    self.tables[m][ctx][nxt] += 1
        return self

    def predict_next_vec(self, history: Sequence[str]) -> np.ndarray:
        cnt = None
        for m in range(min(self.max_order, len(history)), 0, -1):
            tbl = self.tables.get(m)
            if tbl is None:
                continue
            ctx = tuple(history[-m:])
            c = tbl.get(ctx)
            if c is not None and sum(c.values()) >= self.min_count:
                cnt = c
                break
        vec = np.full(self.n_agents, self.smoothing / self.n_agents, dtype=np.float64)
        src = cnt if cnt is not None else self.unigram
        for a, c in src.items():
            idx = self._ids.get(a)
            if idx is not None:
                vec[idx] += c
        s = float(vec.sum())
        return (vec / s) if s > 0 else np.full(self.n_agents, 1.0 / self.n_agents)

    def num_contexts(self) -> int:
        return sum(len(tbl) for tbl in self.tables.values())

    def num_nonzero_transitions(self) -> int:
        return sum(len(cnt) for tbl in self.tables.values() for cnt in tbl.values())


class LastNonSharedRoleBaseline:
    """Simple domain-aware rule baseline: tracks the most recent non-shared role
    (identifying shared roles strictly from training data as roles with >1 distinct
    incoming predecessors OR high in-degree, plus current role) and learns empirical
    P(next | current_role, last_non_shared_role).
    """

    def __init__(self, agents: Sequence[str], smoothing: float = 0.05):
        self.agents = list(agents)
        self._ids = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.smoothing = smoothing
        self.shared_roles: set = set()
        self.table: Dict[Tuple[str, Optional[str]], Counter] = defaultdict(Counter)
        self.fallback: Dict[str, Counter] = defaultdict(Counter)

    def fit(self, sequences: Sequence[Sequence[str]]) -> "LastNonSharedRoleBaseline":
        # Automatically identify shared roles strictly from training trajectories:
        # any role preceded by >= 2 distinct predecessors, OR preceded only by an already-shared role.
        preds = defaultdict(set)
        for seq in sequences:
            for a, b in zip(seq[:-1], seq[1:]):
                preds[b].add(a)
        shared = {r for r, ps in preds.items() if len(ps) >= 2}
        changed = True
        while changed:
            changed = False
            for r, ps in preds.items():
                if r not in shared and ps and all(p in shared for p in ps):
                    # Only mark inner corridor tools (roles that also have outgoing transitions)
                    shared.add(r)
                    changed = True
        # Exclude terminal roles (no outgoing edges) and entry roles (no incoming edges)
        has_out = {a for seq in sequences for a in seq[:-1]}
        self.shared_roles = {r for r in shared if r in has_out}

        for seq in sequences:
            last_ns: Optional[str] = None
            for i in range(len(seq) - 1):
                cur, nxt = seq[i], seq[i + 1]
                if cur not in self.shared_roles:
                    last_ns = cur
                self.table[(cur, last_ns)][nxt] += 1
                self.fallback[cur][nxt] += 1
        return self

    def predict_next_vec(self, history: Sequence[str]) -> np.ndarray:
        cur = history[-1]
        last_ns = None
        for r in history:
            if r not in self.shared_roles:
                last_ns = r
        cnt = self.table.get((cur, last_ns)) or self.fallback.get(cur)
        vec = np.full(self.n_agents, self.smoothing / self.n_agents, dtype=np.float64)
        if cnt is not None:
            for a, c in cnt.items():
                idx = self._ids.get(a)
                if idx is not None:
                    vec[idx] += c
        s = float(vec.sum())
        return (vec / s) if s > 0 else np.full(self.n_agents, 1.0 / self.n_agents)


# =============================================================================
# 4. Evaluation Metrics (Test-Set + Exact Population + Bootstrap CI + MI)
# =============================================================================

def multiclass_brier(probs: np.ndarray, target_idx: int) -> float:
    """Sum of squared errors over all classes: sum_a (p_a - I[a == y])^2."""
    diff = probs.copy()
    if 0 <= target_idx < len(diff):
        diff[target_idx] -= 1.0
        return float(np.dot(diff, diff))
    # OOV target: 1^2 + sum p_a^2
    return float(1.0 + np.dot(diff, diff))


def eval_predictor_on_trajectories(
    predict_fn,
    trajectories: Sequence[Sequence[str]],
    vocab: Sequence[str],
    exit_pos_fn=None,
) -> Dict[str, float]:
    """Evaluate any strictly online predictor `predict_fn(history_list) -> np.ndarray(|vocab|)`.
    Uses exact trajectory-count aggregation (mathematically identical to per-trajectory loop).
    """
    ids = {a: i for i, a in enumerate(vocab)}
    tot = ok1 = exit_tot = exit_ok = 0
    brier_sum = nll_sum = exit_brier_sum = exit_nll_sum = 0.0
    eps = 1e-12

    seq_counts = Counter(tuple(s) for s in trajectories)
    for seq, w in seq_counts.items():
        seq_list = list(seq)
        ep = exit_pos_fn(seq_list) if exit_pos_fn is not None else (len(seq_list) - 3)
        for i in range(len(seq_list) - 1):
            probs = predict_fn(seq_list[: i + 1])
            nxt = seq_list[i + 1]
            t_idx = ids.get(nxt, -1)
            pred_idx = int(np.argmax(probs))
            is_ok = int(t_idx >= 0 and pred_idx == t_idx)
            br = multiclass_brier(probs, t_idx)
            p_true = float(probs[t_idx]) if t_idx >= 0 else 0.0
            nll = -math.log(max(eps, p_true))

            tot += w
            ok1 += w * is_ok
            brier_sum += w * br
            nll_sum += w * nll
            if i == ep:
                exit_tot += w
                exit_ok += w * is_ok
                exit_brier_sum += w * br
                exit_nll_sum += w * nll

    return {
        "all_top1": ok1 / max(1, tot),
        "all_brier": brier_sum / max(1, tot),
        "all_nll": nll_sum / max(1, tot),
        "exit_top1": exit_ok / max(1, exit_tot),
        "exit_brier": exit_brier_sum / max(1, exit_tot),
        "exit_nll": exit_nll_sum / max(1, exit_tot),
        "n_exit": exit_tot,
    }


def eval_cloned_hmm_fast(
    model: ClonedHMMModel,
    trajectories: Sequence[Sequence[str]],
    exit_pos_fn=None,
) -> Dict[str, float]:
    """Fast exact online forward-filtering evaluation using exact trajectory-count aggregation."""
    ids = model._ids
    n_a = model.n_agents
    tot = ok1 = exit_tot = exit_ok = 0
    brier_sum = nll_sum = exit_brier_sum = exit_nll_sum = 0.0
    eps = 1e-12

    seq_counts = Counter(tuple(s) for s in trajectories)
    for seq, w in seq_counts.items():
        ep = exit_pos_fn(seq) if exit_pos_fn is not None else (len(seq) - 3)
        prev_idx = None
        post_b = None
        for i in range(len(seq) - 1):
            cur_idx = ids.get(seq[i])
            if cur_idx is None:
                prev_idx, post_b = None, None
                probs = np.full(n_a, 1.0 / n_a)
            else:
                post_b = model.update_block(prev_idx, post_b, cur_idx)
                prev_idx = cur_idx
                probs = model.predict_next_from_block(cur_idx, post_b)
            nxt = seq[i + 1]
            t_idx = ids.get(nxt, -1)
            pred_idx = int(np.argmax(probs))
            is_ok = int(t_idx >= 0 and pred_idx == t_idx)
            br = multiclass_brier(probs, t_idx)
            p_true = float(probs[t_idx]) if t_idx >= 0 else 0.0
            nll = -math.log(max(eps, p_true))

            tot += w
            ok1 += w * is_ok
            brier_sum += w * br
            nll_sum += w * nll
            if i == ep:
                exit_tot += w
                exit_ok += w * is_ok
                exit_brier_sum += w * br
                exit_nll_sum += w * nll

    return {
        "all_top1": ok1 / max(1, tot),
        "all_brier": brier_sum / max(1, tot),
        "all_nll": nll_sum / max(1, tot),
        "exit_top1": exit_ok / max(1, exit_tot),
        "exit_brier": exit_brier_sum / max(1, exit_tot),
        "exit_nll": exit_nll_sum / max(1, exit_tot),
        "n_exit": exit_tot,
    }


def eval_exact_population_exit(
    pred_full_matrix: np.ndarray,
    vocab: Sequence[str],
    domains: Sequence[str],
    Q_true: np.ndarray,
    entry_prior: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Compute exact population-expectation Exit Top-1, Multiclass Brier, and NLL
    under the known Protocol B generating distribution (zero test sampling noise).

    pred_full_matrix: shape (B, |vocab|), row i is predicted next-role distribution
                      after observing [Planner_i, Shared_1, ..., Shared_L].
    """
    B = len(domains)
    ids = {a: idx for idx, a in enumerate(vocab)}
    analyst_ids = [ids.get(f"Analyst_{d}", -1) for d in domains]
    pi = np.full(B, 1.0 / B) if entry_prior is None else np.asarray(entry_prior, dtype=np.float64)

    pop_top1 = 0.0
    pop_brier = 0.0
    pop_nll = 0.0
    eps = 1e-12

    for i in range(B):
        p = pred_full_matrix[i]
        pred_idx = int(np.argmax(p))
        p_norm2 = float(np.dot(p, p))
        for j in range(B):
            q_ij = float(Q_true[i, j])
            t_idx = analyst_ids[j]
            w = float(pi[i]) * q_ij
            if t_idx >= 0 and pred_idx == t_idx:
                pop_top1 += w
            # ||p - e_t||^2 = ||p||^2 - 2*p_t + 1
            p_t = float(p[t_idx]) if t_idx >= 0 else 0.0
            pop_brier += w * (p_norm2 - 2.0 * p_t + 1.0)
            pop_nll += w * (-math.log(max(eps, p_t)))

    return {"pop_exit_top1": pop_top1, "pop_exit_brier": pop_brier, "pop_exit_nll": pop_nll}


def compute_corridor_mutual_information(
    model: ClonedHMMModel,
    domains: Sequence[str],
    shared_seq: Sequence[str],
    entry_prior: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Compute I(B; Z_l) in bits at each corridor position l = 1..L, plus clone posterior tensor.

    For uniform entry B ~ pi, at corridor step l (after observing Planner_b, Shared_1..Shared_l):
      P(B=b, Z_l=k) = pi_b * P_model(Z_l = (Shared_l, k) | B=b, Shared_1..l)
      I(B; Z_l) = sum_{b,k} P(b, k) * log2( P(b, k) / (P(b) P(k)) )
    Also reports posterior occupancy and effective clone count exp(H(Z_l)).
    """
    B = len(domains)
    L = len(shared_seq)
    c = model.clones
    pi = np.full(B, 1.0 / B) if entry_prior is None else np.asarray(entry_prior, dtype=np.float64)

    # posteriors[l, b, k] = P(Z_l = k | B = b)
    posteriors = np.zeros((L, B, c), dtype=np.float64)
    mi_bits = np.zeros(L, dtype=np.float64)
    eff_clones = np.zeros(L, dtype=np.float64)
    occupancies = np.zeros((L, c), dtype=np.float64)

    for b, d in enumerate(domains):
        p_idx = model._ids.get(f"Planner_{d}")
        if p_idx is None:
            posteriors[:, b, :] = 1.0 / c
            continue
        post_b = model.update_block(None, None, p_idx)
        cur_idx = p_idx
        for l_idx, role in enumerate(shared_seq):
            r_idx = model._ids.get(role)
            if r_idx is None:
                posteriors[l_idx:, b, :] = 1.0 / c
                break
            post_b = model.update_block(cur_idx, post_b, r_idx)
            cur_idx = r_idx
            posteriors[l_idx, b, :] = post_b

    for l_idx in range(L):
        joint = pi[:, None] * posteriors[l_idx]  # (B, c)
        p_z = joint.sum(axis=0)                  # (c,)
        occupancies[l_idx] = p_z
        mi = 0.0
        for b in range(B):
            for k in range(c):
                if joint[b, k] > 1e-15 and p_z[k] > 1e-15 and pi[b] > 1e-15:
                    mi += joint[b, k] * math.log2(joint[b, k] / (pi[b] * p_z[k]))
        mi_bits[l_idx] = max(0.0, mi)
        hz = -sum(p * math.log(p) for p in p_z if p > 1e-15)
        eff_clones[l_idx] = math.exp(hz)

    return {
        "mi_bits": mi_bits.tolist(),
        "eff_clones": eff_clones.tolist(),
        "occupancies": occupancies.tolist(),
        "posteriors": posteriors,  # shape (L, B, c)
    }


def paired_bootstrap_ci(
    vals_a: Sequence[float],
    vals_b: Optional[Sequence[float]] = None,
    n_boot: int = 5000,
    seed: int = 2025,
) -> Dict[str, float]:
    """Compute mean, SD, and 95% bootstrap CI (for single series or paired difference a - b)."""
    a = np.asarray(vals_a, dtype=np.float64)
    arr = a if vals_b is None else (a - np.asarray(vals_b, dtype=np.float64))
    n = len(arr)
    mean = float(np.mean(arr)) if n > 0 else float("nan")
    sd = float(np.std(arr, ddof=1)) if n > 1 else 0.0
    if n <= 1:
        return {"n": n, "mean": mean, "sd": sd, "ci_lo": mean, "ci_hi": mean}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"n": n, "mean": mean, "sd": sd, "ci_lo": float(lo), "ci_hi": float(hi)}


def exact_theory_brier_bound(n_branches: int, c: int, correct_prob: float = 0.9) -> Dict[str, float]:
    """Exact Eckart-Young & row-stochastic tight Brier lower bound for symmetric Q = rho*I + (1-rho)*U."""
    wrong = (1.0 - correct_prob) / max(1, n_branches - 1)
    rho = correct_prob - wrong
    bs_bayes = 1.0 - correct_prob ** 2 - (n_branches - 1) * (wrong ** 2)
    c_eff = min(max(1, c), n_branches)
    bs_bound = bs_bayes + ((n_branches - c_eff) / n_branches) * (rho ** 2)
    return {"bs_bayes": bs_bayes, "rho": rho, "bs_bound": bs_bound}


def construct_explicit_optimal_cloned_hmm(
    corridor_len: int,
    n_branches: int,
    clones: int,
    correct_prob: float = 0.9,
) -> ClonedHMMModel:
    """Explicit constructive proof for Proposition 2 & 3:
    Partitions the B branches into min(c, B) non-empty clone groups along the corridor,
    achieving the EXACT theoretical Brier bound BS_Bayes + ((B - min(c,B))/B) * rho^2.
    """
    domains = branch_names(n_branches)
    shared = [f"SharedTool_{i+1}" for i in range(corridor_len)]
    agents = sorted(
        [f"Planner_{d}" for d in domains]
        + shared
        + [f"Analyst_{d}" for d in domains]
        + [f"Summary_{d}" for d in domains]
    )
    ids = {a: i for i, a in enumerate(agents)}
    n_a = len(agents)
    size = n_a * clones

    # Partition B branches into k = min(c, B) non-empty groups:
    # first k-1 branches get dedicated clones 0..k-2; remaining branches share clone k-1
    k = min(clones, n_branches)
    branch_to_clone = [min(b, k - 1) for b in range(n_branches)]
    group_members = defaultdict(list)
    for b, g in enumerate(branch_to_clone):
        group_members[g].append(b)

    Q = protocol_b_true_Q(n_branches, correct_prob)
    eps = 1e-12
    initial = np.full(size, eps, dtype=np.float64)
    trans = np.full((size, size), eps, dtype=np.float64)

    for b, d in enumerate(domains):
        p_id = ids[f"Planner_{d}"]
        s0_id = ids[shared[0]]
        g = branch_to_clone[b]
        initial[p_id * clones + 0] = 1.0 / n_branches
        # Planner_b -> SharedTool_1 clone g
        trans[p_id * clones + 0, s0_id * clones + g] = 1.0

    # Along corridor: SharedTool_l clone g -> SharedTool_{l+1} clone g
    for l_idx in range(corridor_len - 1):
        sl_id = ids[shared[l_idx]]
        sn_id = ids[shared[l_idx + 1]]
        for g in range(k):
            trans[sl_id * clones + g, sn_id * clones + g] = 1.0

    # Exit: SharedTool_L clone g -> Analyst_j with mean of Q[b, j] over b in group g
    s_last = ids[shared[-1]]
    for g in range(k):
        members = group_members[g]
        avg_q = Q[members].mean(axis=0)
        for j, d in enumerate(domains):
            a_id = ids[f"Analyst_{d}"]
            trans[s_last * clones + g, a_id * clones + 0] = float(avg_q[j])

    # Analyst_j -> Summary_j -> self-absorbing
    for d in domains:
        a_id = ids[f"Analyst_{d}"]
        u_id = ids[f"Summary_{d}"]
        trans[a_id * clones + 0, u_id * clones + 0] = 1.0
        trans[u_id * clones + 0, u_id * clones + 0] = 1.0

    initial /= initial.sum()
    trans /= trans.sum(axis=-1, keepdims=True)
    return ClonedHMMModel(agents, clones, initial, trans)
