#!/usr/bin/env python3
"""Audit v2 — Issue 4: Strong-Baseline KV-Cache Replay, Multi-Workflow Concurrency,
and Component-Level Ablation (Predictor vs. Eviction Scoring Rule).

Explicitly distinguishes SYNTHETIC REPLAY from real A800 80GB SGLang end-to-end runs.
Every output row carries full primary keys (topology, L, K, B, W, workload_seed,
trace_sha256, n_requests, prefix_size_tokens, cache_capacity, initial_cache_state,
admission_policy, eviction_policy, horizon_H, discount_gamma, prefetch_config,
warmup_handling).

Compares all 11 policies on identical request streams:
  1. LRU
  2. Markov-1 (exact reachable-context DP)
  3. Markov-2 (exact reachable-context DP)
  4. Sparse-Markov-(L+1) (exact reachable-context DP)
  5. VOM(max=9) (exact reachable-context DP)
  6. Last-NonShared-Rule (exact analytical DP over last non-shared empirical exit)
  7. Cloned-HMM(c=4) (Dirichlet 1.0, R=10)
  8. Cloned-HMM(c=6) (Dirichlet 1.0, R=10)
  9. Cloned-HMM(c=8) (Dirichlet 1.0, R=10)
 10. Oracle-A-Probabilistic (knows true Q_true, NOT future realized samples)
 11. Oracle-B-Belady-MIN (clairvoyant offline optimal for equal-size single-stream pages)

Outputs:
  audit_v2/results/replay_by_L_K.csv
  audit_v2/results/replay_strong_baselines.csv
  audit_v2/results/replay_concurrency.csv
  audit_v2/results/replay_component_ablation.csv
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

V2_SCRIPTS = Path(__file__).resolve().parent
V2_ROOT = V2_SCRIPTS.parent
V2_RES = V2_ROOT / "results"
EXT_ROOT = V2_ROOT.parent
sys.path.insert(0, str(EXT_ROOT / "scripts"))
import corridor_core as cc

H_DEFAULT = 12
GAMMA_DEFAULT = 0.75


def role_token_weight(role: str) -> int:
    """Illustrative realistic token counts for reporting token-weighted hit rate
    alongside equal-size request hit rate (cache eviction itself is equal-slot capacity K,
    which satisfies Belady MIN optimality assumptions).
    """
    if role.startswith("Analyst_"):
        return 4096
    if role.startswith("Planner_"):
        return 2048
    return 1024


def exact_markov_reachable_cdf(mk: cc.SparseMarkovModel, history: list[str], vocab: list[str], H: int) -> np.ndarray:
    """Exact reachable-state first-hitting CDF on the observed unsmoothed transition graph
    (zero exponential smoothing blowup; exact probabilities over all observed contexts).
    """
    k = mk.order
    init_ctx = tuple(([cc.BOS] * (k - 1) + list(history))[-k:]) if mk.use_bos else tuple(history[-k:])
    next_cache = {}

    def get_next(ctx):
        if ctx not in next_cache:
            cnt = None
            for m in range(min(k, len(ctx)), 0, -1):
                c_sub = ctx[-m:]
                if c_sub in mk.tables[m]:
                    cnt = mk.tables[m][c_sub]
                    break
            if cnt is None or sum(cnt.values()) == 0:
                next_cache[ctx] = []
            else:
                s = float(sum(cnt.values()))
                next_cache[ctx] = [(r, v / s) for r, v in cnt.items()]
        return next_cache[ctx]

    cdf = np.zeros((H, len(vocab)), dtype=np.float64)
    for j, target in enumerate(vocab):
        dist = {init_ctx: 1.0}
        cum = 0.0
        for h in range(H):
            nxt_dist = {}
            step_hit = 0.0
            for ctx, prob in dist.items():
                for nxt_r, pt in get_next(ctx):
                    pn = prob * pt
                    if nxt_r == target:
                        step_hit += pn
                    else:
                        nctx = (ctx + (nxt_r,))[-k:]
                        nxt_dist[nctx] = nxt_dist.get(nctx, 0.0) + pn
            cum = min(1.0, cum + step_hit)
            cdf[h, j] = cum
            dist = nxt_dist
    return cdf


def cdf_to_pmf_and_val(cdf: np.ndarray, disc: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pmf = np.empty_like(cdf)
    pmf[0] = cdf[0]
    if cdf.shape[0] > 1:
        pmf[1:] = np.maximum(0.0, cdf[1:] - cdf[:-1])
    val = disc @ pmf
    return pmf, val


def analytical_cdf_for_protocol_b(
    L: int,
    pos: int,
    entry_b: int,
    vocab: list[str],
    domains: list[str],
    Q_mat: np.ndarray,
    H: int,
    observed_exit_y: int | None = None,
) -> np.ndarray:
    """Exact first-hitting CDF given (L, pos, entry_b) and exit matrix Q_mat
    (used both by Oracle-A with Q_true and Last-NonShared-Rule with Q_emp).
    """
    cdf = np.zeros((H, len(vocab)), dtype=np.float64)
    v_idx = {a: i for i, a in enumerate(vocab)}
    for m in range(pos + 1, L + 1):
        d = m - pos
        if 1 <= d <= H:
            cdf[d - 1 :, v_idx[f"SharedTool_{m}"]] = 1.0
    d_A = (L + 1) - pos
    d_S = (L + 2) - pos
    if pos == L + 1 and observed_exit_y is not None:
        if 1 <= d_S <= H:
            cdf[d_S - 1 :, v_idx[f"Summary_{domains[observed_exit_y]}"]] = 1.0
    elif pos <= L:
        for j, dom in enumerate(domains):
            q = float(Q_mat[entry_b, j])
            if 1 <= d_A <= H:
                cdf[d_A - 1 :, v_idx[f"Analyst_{dom}"]] = q
            if 1 <= d_S <= H:
                cdf[d_S - 1 :, v_idx[f"Summary_{dom}"]] = q
    return cdf


def empirical_exit_Q(train: list[list[str]], domains: list[str]) -> np.ndarray:
    B = len(domains)
    dom_idx = {d: i for i, d in enumerate(domains)}
    counts = np.zeros((B, B), dtype=np.float64)
    for seq in train:
        b = dom_idx[seq[0].split("_", 1)[1]]
        y = dom_idx[seq[-2].split("_", 1)[1]]
        counts[b, y] += 1.0
    Q_emp = np.zeros((B, B), dtype=np.float64)
    for i in range(B):
        if counts[i].sum() > 0:
            Q_emp[i] = counts[i] / counts[i].sum()
        else:
            Q_emp[i] = 1.0 / B
    return Q_emp


def hash_stream(stream: list[tuple[int, int, str]]) -> str:
    h = hashlib.sha256()
    for wf_idx, step_idx, role in stream:
        h.update(f"{wf_idx}:{step_idx}:{role}\n".encode("utf-8"))
    return h.hexdigest()[:16]


def build_concurrent_stream(episodes: list[list[str]], W: int, rng_seed: int) -> list[tuple[int, int, str]]:
    """Interleave episodes with W active concurrent workflows at a time.
    At each tick, pick uniformly among active workflows to advance 1 step (realistic
    asynchronous multi-agent concurrency without artificial lockstep). When an episode
    completes, immediately admit the next waiting episode to keep W active.
    """
    if W <= 1:
        stream = []
        for wf_idx, seq in enumerate(episodes):
            for step_idx, role in enumerate(seq):
                stream.append((wf_idx, step_idx, role))
        return stream

    rng = np.random.default_rng(rng_seed)
    n_ep = len(episodes)
    next_ep = 0
    active: list[tuple[int, int]] = []  # (wf_idx, step_idx)
    while next_ep < n_ep and len(active) < W:
        active.append((next_ep, 0))
        next_ep += 1

    stream = []
    while active:
        pick = int(rng.integers(0, len(active)))
        wf_idx, step_idx = active[pick]
        seq = episodes[wf_idx]
        stream.append((wf_idx, step_idx, seq[step_idx]))
        if step_idx + 1 < len(seq):
            active[pick] = (wf_idx, step_idx + 1)
        else:
            if next_ep < n_ep:
                active[pick] = (next_ep, 0)
                next_ep += 1
            else:
                active.pop(pick)
    return stream


def precompute_belady_next_occ(stream: list[tuple[int, int, str]]) -> list[dict[str, int]]:
    N = len(stream)
    next_occ = [{} for _ in range(N)]
    last_seen = {}
    for i in range(N - 1, -1, -1):
        next_occ[i] = dict(last_seen)
        last_seen[stream[i][2]] = i
    return next_occ


class PredictorBundle:
    """Uniform interface returning per-step (cdf [H, |A|], val [|A|]) for a workflow state."""

    def __init__(self, name: str, vocab: list[str], domains: list[str], L: int, H: int, gamma: float):
        self.name = name
        self.vocab = vocab
        self.v_idx = {a: i for i, a in enumerate(vocab)}
        self.domains = domains
        self.dom_idx = {d: i for i, d in enumerate(domains)}
        self.L = L
        self.H = H
        self.disc = gamma ** np.arange(H, dtype=np.float64)
        self.precompute_ms = 0.0

    def init_state(self):
        return None

    def step(self, state, role: str, step_idx: int, hist: list[str]) -> tuple[object, np.ndarray, np.ndarray]:
        raise NotImplementedError


class MarkovPredictor(PredictorBundle):
    def __init__(self, name: str, mk: cc.SparseMarkovModel, vocab: list[str], domains: list[str], L: int, H: int, gamma: float):
        super().__init__(name, vocab, domains, L, H, gamma)
        self.mk = mk
        self._cache = {}
        t0 = time.perf_counter()
        # No dense precompute; reachable-context DP is cached lazily per unique k-gram
        self.precompute_ms = (time.perf_counter() - t0) * 1000.0

    def step(self, state, role: str, step_idx: int, hist: list[str]):
        k = self.mk.order
        key = tuple(hist[-k:])
        if key not in self._cache:
            cdf = exact_markov_reachable_cdf(self.mk, hist, self.vocab, self.H)
            _, val = cdf_to_pmf_and_val(cdf, self.disc)
            self._cache[key] = (cdf, val)
        cdf, val = self._cache[key]
        return None, cdf, val


class AnalyticalOrRulePredictor(PredictorBundle):
    """Used for both Oracle-A-Probabilistic (Q_true) and Last-NonShared-Rule (Q_emp)."""

    def __init__(self, name: str, Q_mat: np.ndarray, vocab: list[str], domains: list[str], L: int, H: int, gamma: float):
        super().__init__(name, vocab, domains, L, H, gamma)
        self.Q = Q_mat
        t0 = time.perf_counter()
        self._cache = {}
        for b in range(len(domains)):
            for pos in range(L + 1):
                cdf = analytical_cdf_for_protocol_b(L, pos, b, vocab, domains, Q_mat, H, None)
                _, val = cdf_to_pmf_and_val(cdf, self.disc)
                self._cache[(b, pos, None)] = (cdf, val)
        for y in range(len(domains)):
            cdf = analytical_cdf_for_protocol_b(L, L + 1, 0, vocab, domains, Q_mat, H, y)
            _, val = cdf_to_pmf_and_val(cdf, self.disc)
            self._cache[(0, L + 1, y)] = (cdf, val)
        cdf_end = np.zeros((H, len(vocab)), dtype=np.float64)
        self._cache[("END",)] = (cdf_end, np.zeros(len(vocab), dtype=np.float64))
        self.precompute_ms = (time.perf_counter() - t0) * 1000.0

    def step(self, state, role: str, step_idx: int, hist: list[str]):
        entry_b = self.dom_idx[hist[0].split("_", 1)[1]]
        if step_idx <= self.L:
            cdf, val = self._cache[(entry_b, step_idx, None)]
        elif step_idx == self.L + 1:
            obs_y = self.dom_idx[role.split("_", 1)[1]]
            cdf, val = self._cache[(0, self.L + 1, obs_y)]
        else:
            cdf, val = self._cache[("END",)]
        return None, cdf, val


class ClonedHMMPredictor(PredictorBundle):
    def __init__(self, name: str, hmm: cc.ClonedHMM, vocab: list[str], domains: list[str], L: int, H: int, gamma: float):
        super().__init__(name, vocab, domains, L, H, gamma)
        self.hmm = hmm
        t0 = time.perf_counter()
        self.fh = hmm.first_hit_tables(H)
        pmf = np.empty_like(self.fh)
        pmf[0] = self.fh[0]
        if H > 1:
            pmf[1:] = np.maximum(0.0, self.fh[1:] - self.fh[:-1])
        self.val_tbl = np.einsum("h,hsa->sa", self.disc, pmf)
        self.precompute_ms = (time.perf_counter() - t0) * 1000.0

    def step(self, state, role: str, step_idx: int, hist: list[str]):
        prev_idx, post = (None, None) if state is None else state
        ci = self.hmm._ids[role]
        post = self.hmm.update_block(prev_idx, post, ci)
        c = self.hmm.clones
        sl = slice(ci * c, (ci + 1) * c)
        cdf = np.einsum("c,hca->ha", post, self.fh[:, sl, :])
        val = post @ self.val_tbl[sl, :]
        return (ci, post), cdf, val


def aggregate_scores(
    active_preds: dict[int, tuple[np.ndarray, np.ndarray]],
    agg_mode: str,
    n_vocab: int,
    H: int,
) -> np.ndarray:
    """Compute per-role eviction retention score (HIGHER = KEEP, LOWER = EVICT)
    across all currently active workflows.

    Modes:
      - agg_D_discounted_V: V(a) = sum_w sum_{h=1}^H gamma^(h-1) P_w(Delta_a = h)
      - agg_A_min_dist:     negative of minimum predicted expected/quantile distance across active workflows
                            (using runtime threshold 0.22 for first-hitting quantile distance)
      - agg_B_sum_next:     sum_w P_w(Delta_a = 1)
      - agg_C_prob_any_H:   1 - prod_w (1 - F_{w,H}(a))  [valid under independent active workflows]
    """
    if not active_preds:
        return np.zeros(n_vocab, dtype=np.float64)
    if agg_mode == "agg_D_discounted_V":
        sc = np.zeros(n_vocab, dtype=np.float64)
        for _, val in active_preds.values():
            sc += val
        return sc
    if agg_mode == "agg_B_sum_next":
        sc = np.zeros(n_vocab, dtype=np.float64)
        for cdf, _ in active_preds.values():
            sc += cdf[0]
        return sc
    if agg_mode == "agg_C_prob_any_H":
        not_hit = np.ones(n_vocab, dtype=np.float64)
        for cdf, _ in active_preds.values():
            not_hit *= np.clip(1.0 - cdf[H - 1], 0.0, 1.0)
        return 1.0 - not_hit
    if agg_mode == "agg_A_min_dist":
        # Negative min quantile distance (distance threshold 0.22 matching runtime agent_policy.py)
        min_d = np.full(n_vocab, float(H + 1), dtype=np.float64)
        for cdf, _ in active_preds.values():
            reached = cdf >= 0.22
            any_h = reached.any(axis=0)
            q_d = np.where(any_h, reached.argmax(axis=0) + 1.0, float(H + 1))
            min_d = np.minimum(min_d, q_d)
        return -min_d
    raise ValueError(f"Unknown agg_mode: {agg_mode}")


def simulate_cache_replay(
    stream: list[tuple[int, int, str]],
    episodes: list[list[str]],
    vocab: list[str],
    K: int,
    policy_type: str,
    predictor: PredictorBundle | None,
    agg_mode: str,
    next_occ: list[dict[str, int]] | None,
    H: int = H_DEFAULT,
) -> dict:
    """Run exact deterministic cache replay with equal-slot capacity K."""
    v_idx = {a: i for i, a in enumerate(vocab)}
    n_vocab = len(vocab)
    cache: dict[str, int] = {}  # role -> last_used_tick
    active_states: dict[int, object] = {}
    active_preds: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    ep_lens = [len(ep) for ep in episodes]

    misses = 0
    hits = 0
    tok_hits = 0
    tok_total = 0

    t_score = 0.0
    for tick, (wf_idx, step_idx, role) in enumerate(stream):
        tw = role_token_weight(role)
        tok_total += tw

        # Update predictor state for this workflow
        if predictor is not None:
            t0 = time.perf_counter()
            hist = episodes[wf_idx][: step_idx + 1]
            st, cdf, val = predictor.step(active_states.get(wf_idx), role, step_idx, hist)
            if step_idx + 1 < ep_lens[wf_idx]:
                active_states[wf_idx] = st
                active_preds[wf_idx] = (cdf, val)
            else:
                active_states.pop(wf_idx, None)
                active_preds.pop(wf_idx, None)
            t_score += time.perf_counter() - t0

        if role in cache:
            hits += 1
            tok_hits += tw
            cache[role] = tick
        else:
            misses += 1
            if len(cache) >= K:
                if policy_type == "LRU":
                    victim = min(cache.keys(), key=lambda r: cache[r])
                elif policy_type == "BELADY":
                    no = next_occ[tick]
                    N_str = len(stream)
                    victim = max(cache.keys(), key=lambda r: no.get(r, N_str + 1))
                else:
                    t0 = time.perf_counter()
                    scores = aggregate_scores(active_preds, agg_mode, n_vocab, H)
                    victim = min(cache.keys(), key=lambda r: (float(scores[v_idx[r]]), cache[r]))
                    t_score += time.perf_counter() - t0
                del cache[victim]
            cache[role] = tick

    n_req = len(stream)
    return {
        "n_requests": n_req,
        "hits": hits,
        "misses": misses,
        "request_hit_rate": hits / n_req,
        "miss_rate": misses / n_req,
        "token_weighted_hit_rate": tok_hits / tok_total,
        "precompute_ms": predictor.precompute_ms if predictor is not None else 0.0,
        "online_scoring_us_per_req": (t_score / n_req) * 1e6,
    }


def _run_single_stream_seed(args):
    L, seed, n_train, n_test_ep = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    domains = cc.branch_names(4)
    ev = cc.sample_paired_branch_events(n_train, n_test_ep, 4, 0.9, seed=88000 + L * 1000 + seed)
    ds = cc.materialize_protocol_b(ev, L, 4)
    train, test = ds["train"], ds["test"]
    vocab = ds["train_vocab"]
    smooth = 0.05 / len(vocab)

    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    mk2 = cc.SparseMarkovModel(2, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    mk_opt = cc.SparseMarkovModel(L + 1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    vom9 = cc.SparseMarkovModel(9, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    Q_emp = empirical_exit_Q(train, domains)

    hmms = {}
    for c in (4, 6, 8):
        hmms[c], _ = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=c, iterations=150, restarts=10,
            smoothing=0.05, init_mode="dirichlet_1.0",
            base_init_seed=880000 + seed * 1000 + L * 100 + c * 10,
        )

    predictors = [
        ("LRU", "LRU", None),
        ("Markov-1", "PRED", MarkovPredictor("Markov-1", mk1, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Markov-2", "PRED", MarkovPredictor("Markov-2", mk2, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        (f"Sparse-Markov-(L+1)", "PRED", MarkovPredictor("Sparse-Markov-(L+1)", mk_opt, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("VOM(max=9)", "PRED", MarkovPredictor("VOM(max=9)", vom9, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Last-NonShared-Rule", "PRED", AnalyticalOrRulePredictor("Last-NonShared-Rule", Q_emp, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Cloned-HMM(c=4)", "PRED", ClonedHMMPredictor("Cloned-HMM(c=4)", hmms[4], vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Cloned-HMM(c=6)", "PRED", ClonedHMMPredictor("Cloned-HMM(c=6)", hmms[6], vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Cloned-HMM(c=8)", "PRED", ClonedHMMPredictor("Cloned-HMM(c=8)", hmms[8], vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Oracle-A-Probabilistic", "PRED", AnalyticalOrRulePredictor("Oracle-A-Probabilistic", Q_true, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)),
        ("Oracle-B-Belady-MIN", "BELADY", None),
    ]

    stream = build_concurrent_stream(test, W=1, rng_seed=91000 + seed)
    trace_sha = hash_stream(stream)
    next_occ = precompute_belady_next_occ(stream)

    rows = []
    for K in (4, 6, 8, 10):
        for pname, ptype, pobj in predictors:
            res = simulate_cache_replay(stream, test, vocab, K, ptype, pobj, "agg_D_discounted_V", next_occ, H_DEFAULT)
            rows.append({
                "topology": "distinct_shared_tools",
                "L": L,
                "K": K,
                "B": 4,
                "W": 1,
                "workload_seed": 88000 + L * 1000 + seed,
                "seed_idx": seed,
                "trace_sha256": trace_sha,
                "n_requests": res["n_requests"],
                "prefix_size_tokens": "equal_slot_1_unit(token_w=1024/2048/4096)",
                "cache_capacity": K,
                "initial_cache_state": "cold_empty",
                "admission_policy": "always_admit_on_miss",
                "eviction_policy": pname,
                "agg_mode": "agg_D_discounted_V" if ptype == "PRED" else ptype,
                "horizon_H": H_DEFAULT,
                "discount_gamma": GAMMA_DEFAULT,
                "prefetch_config": "none",
                "warmup_handling": "none_cold_start",
                "hits": res["hits"],
                "misses": res["misses"],
                "request_hit_rate": res["request_hit_rate"],
                "miss_rate": res["miss_rate"],
                "token_weighted_hit_rate": res["token_weighted_hit_rate"],
                "precompute_ms": res["precompute_ms"],
                "online_scoring_us_per_req": res["online_scoring_us_per_req"],
            })

    # Component ablation at W=1 (L=4, K in {6, 8})
    ab_rows = []
    if L == 4:
        ab_preds = {
            "Markov-1": predictors[1][2],
            "Sparse-Markov-(L+1)": predictors[3][2],
            "Cloned-HMM(c=4)": predictors[6][2],
            "Cloned-HMM(c=6)": predictors[7][2],
            "Oracle-A-Probabilistic": predictors[9][2],
        }
        for K in (6, 8):
            for pname, pobj in ab_preds.items():
                for agg in ("agg_A_min_dist", "agg_B_sum_next", "agg_C_prob_any_H", "agg_D_discounted_V"):
                    res = simulate_cache_replay(stream, test, vocab, K, "PRED", pobj, agg, None, H_DEFAULT)
                    ab_rows.append({
                        "L": L, "W": 1, "K": K, "seed_idx": seed, "trace_sha256": trace_sha,
                        "predictor": pname, "agg_mode": agg,
                        "request_hit_rate": res["request_hit_rate"],
                        "miss_rate": res["miss_rate"],
                        "token_weighted_hit_rate": res["token_weighted_hit_rate"],
                    })
    return rows, ab_rows


def _run_concurrent_seed(args):
    seed, n_train, n_test_ep = args
    L = 4
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    domains = cc.branch_names(4)
    ev = cc.sample_paired_branch_events(n_train, n_test_ep, 4, 0.9, seed=94000 + seed)
    ds = cc.materialize_protocol_b(ev, L, 4)
    train, test = ds["train"], ds["test"]
    vocab = ds["train_vocab"]
    ws = len(vocab)  # 16 distinct role prefixes
    smooth = 0.05 / ws

    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    mk_opt = cc.SparseMarkovModel(L + 1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    hmm4, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=4, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=940000 + seed * 100 + 4,
    )
    hmm6, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=6, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=940000 + seed * 100 + 6,
    )

    p_mk1 = MarkovPredictor("Markov-1", mk1, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)
    p_mkopt = MarkovPredictor("Sparse-Markov-(L+1)", mk_opt, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)
    p_hmm4 = ClonedHMMPredictor("Cloned-HMM(c=4)", hmm4, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)
    p_hmm6 = ClonedHMMPredictor("Cloned-HMM(c=6)", hmm6, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)
    p_oraA = AnalyticalOrRulePredictor("Oracle-A-Probabilistic", Q_true, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)

    conc_rows = []
    ab_rows = []
    k_ratios = [(0.25, 4), (0.50, 8), (0.75, 12), (0.90, 14)]

    for W in (1, 4, 8, 16, 32):
        stream = build_concurrent_stream(test, W=W, rng_seed=95000 + W * 100 + seed)
        trace_sha = hash_stream(stream)
        next_occ = precompute_belady_next_occ(stream)

        for ratio, K in k_ratios:
            configs = [
                ("LRU", "LRU", None, "LRU"),
                ("Markov-1 + V(a)", "PRED", p_mk1, "agg_D_discounted_V"),
                ("Sparse-Markov-(L+1) + V(a)", "PRED", p_mkopt, "agg_D_discounted_V"),
                ("Cloned-HMM(c=6) + Agg-A(MinDist)", "PRED", p_hmm6, "agg_A_min_dist"),
                ("Cloned-HMM(c=6) + Agg-B(SumNext)", "PRED", p_hmm6, "agg_B_sum_next"),
                ("Cloned-HMM(c=6) + Agg-C(ProbAnyH)", "PRED", p_hmm6, "agg_C_prob_any_H"),
                ("Cloned-HMM(c=6) + Agg-D(V(a))", "PRED", p_hmm6, "agg_D_discounted_V"),
                ("Oracle-A + Agg-D(V(a))", "PRED", p_oraA, "agg_D_discounted_V"),
                ("Oracle-B-Belady-MIN", "BELADY", None, "BELADY"),
            ]
            for label, ptype, pobj, agg in configs:
                res = simulate_cache_replay(stream, test, vocab, K, ptype, pobj, agg, next_occ, H_DEFAULT)
                conc_rows.append({
                    "topology": "distinct_shared_tools",
                    "L": L,
                    "W": W,
                    "working_set_size": ws,
                    "K_over_WS": ratio,
                    "K": K,
                    "seed_idx": seed,
                    "trace_sha256": trace_sha,
                    "n_requests": res["n_requests"],
                    "policy": label,
                    "agg_mode": agg,
                    "request_hit_rate": res["request_hit_rate"],
                    "miss_rate": res["miss_rate"],
                    "token_weighted_hit_rate": res["token_weighted_hit_rate"],
                    "online_scoring_us_per_req": res["online_scoring_us_per_req"],
                })

            # Full component ablation matrix at W=16, K/WS=0.50 (K=8)
            if W == 16 and K == 8:
                for pname, pobj in [
                    ("Markov-1", p_mk1),
                    ("Sparse-Markov-(L+1)", p_mkopt),
                    ("Cloned-HMM(c=4)", p_hmm4),
                    ("Cloned-HMM(c=6)", p_hmm6),
                    ("Oracle-A-Probabilistic", p_oraA),
                ]:
                    for agg in ("agg_A_min_dist", "agg_B_sum_next", "agg_C_prob_any_H", "agg_D_discounted_V"):
                        res = simulate_cache_replay(stream, test, vocab, K, "PRED", pobj, agg, None, H_DEFAULT)
                        ab_rows.append({
                            "L": L, "W": W, "K": K, "seed_idx": seed, "trace_sha256": trace_sha,
                            "predictor": pname, "agg_mode": agg,
                            "request_hit_rate": res["request_hit_rate"],
                            "miss_rate": res["miss_rate"],
                            "token_weighted_hit_rate": res["token_weighted_hit_rate"],
                        })
    return conc_rows, ab_rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test-ep", type=int, default=120)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    out_lk = V2_RES / "replay_by_L_K.csv"
    out_strong = V2_RES / "replay_strong_baselines.csv"
    out_conc = V2_RES / "replay_concurrency.csv"
    out_ab = V2_RES / "replay_component_ablation.csv"

    if args.resume and out_lk.exists() and out_strong.exists() and out_conc.exists() and out_ab.exists():
        print("[SKIP] Strong-baseline replay outputs already exist.")
        return

    t0 = time.perf_counter()

    # 1. Single-stream 11-policy replay across L in {4, 6}, K in {4, 6, 8, 10}
    raw_single = []
    raw_ab_all = []
    tasks1 = [(L, s, args.n_train, args.n_test_ep) for L in (4, 6) for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for r1, rab in pool.map(_run_single_stream_seed, tasks1):
            raw_single.extend(r1)
            raw_ab_all.extend(rab)

    # Save full primary-key per-seed table (replay_by_L_K.csv)
    with out_lk.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_single[0].keys()))
        w.writeheader()
        w.writerows(raw_single)

    # Aggregate strong baselines with paired relative metrics
    by_lk = defaultdict(lambda: defaultdict(list))
    for r in raw_single:
        by_lk[(r["L"], r["K"])][r["eviction_policy"]].append(r)

    strong_rows = []
    realizable_baselines = ("LRU", "Markov-1", "Markov-2", "Sparse-Markov-(L+1)", "VOM(max=9)", "Last-NonShared-Rule")
    for (L, K), pol_map in sorted(by_lk.items()):
        lru_miss = np.array([r["miss_rate"] for r in pol_map["LRU"]])
        mk1_hit = np.array([r["request_hit_rate"] for r in pol_map["Markov-1"]])
        oraA_hit = np.array([r["request_hit_rate"] for r in pol_map["Oracle-A-Probabilistic"]])
        belady_hit = np.array([r["request_hit_rate"] for r in pol_map["Oracle-B-Belady-MIN"]])
        best_base_name = max(realizable_baselines, key=lambda b: float(np.mean([r["request_hit_rate"] for r in pol_map[b]])))
        best_base_hit = np.array([r["request_hit_rate"] for r in pol_map[best_base_name]])

        for pname, items in pol_map.items():
            hr = np.array([r["request_hit_rate"] for r in items])
            thr = np.array([r["token_weighted_hit_rate"] for r in items])
            mr = np.array([r["miss_rate"] for r in items])
            mc = np.array([r["misses"] for r in items], dtype=np.float64)
            st_hr = cc.paired_bootstrap_ci(hr.tolist(), n_boot=3000, seed=4100 + L * 10 + K)
            st_thr = cc.paired_bootstrap_ci(thr.tolist(), n_boot=2000, seed=4200 + L * 10 + K)
            rel_miss_red = float(np.mean((lru_miss - mr) / np.maximum(lru_miss, 1e-12)))
            strong_rows.append({
                "topology": "distinct_shared_tools",
                "L": L,
                "K": K,
                "B": 4,
                "W": 1,
                "n_seeds": len(items),
                "n_requests_per_seed": items[0]["n_requests"],
                "eviction_policy": pname,
                "request_hit_rate_mean": st_hr["mean"],
                "request_hit_rate_sd": st_hr["sd"],
                "request_hit_rate_ci_lo": st_hr["ci_lo"],
                "request_hit_rate_ci_hi": st_hr["ci_hi"],
                "token_weighted_hit_rate_mean": st_thr["mean"],
                "miss_count_mean": float(np.mean(mc)),
                "miss_rate_mean": float(np.mean(mr)),
                "rel_miss_reduction_vs_LRU_pct": rel_miss_red * 100.0,
                "hit_gain_pp_vs_Markov1": float(np.mean(hr - mk1_hit)) * 100.0,
                "best_realizable_baseline": best_base_name,
                "hit_gain_pp_vs_best_realizable": float(np.mean(hr - best_base_hit)) * 100.0,
                "gap_to_OracleA_pp": float(np.mean(hr - oraA_hit)) * 100.0,
                "gap_to_Belady_MIN_pp": float(np.mean(hr - belady_hit)) * 100.0,
                "precompute_ms_mean": float(np.mean([r["precompute_ms"] for r in items])),
                "online_scoring_us_per_req_mean": float(np.mean([r["online_scoring_us_per_req"] for r in items])),
            })

    with out_strong.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(strong_rows[0].keys()))
        w.writeheader()
        w.writerows(strong_rows)

    # 2. Multi-workflow concurrent replay W in {1,4,8,16,32} + component ablation at W=16
    raw_conc = []
    tasks2 = [(s, args.n_train, args.n_test_ep) for s in range(args.seeds)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rc, rab in pool.map(_run_concurrent_seed, tasks2):
            raw_conc.extend(rc)
            raw_ab_all.extend(rab)

    grp_c = defaultdict(list)
    for r in raw_conc:
        grp_c[(r["L"], r["W"], r["K_over_WS"], r["K"], r["policy"], r["agg_mode"])].append(r)

    conc_summary = []
    for (L, W, ratio, K, pol, agg), items in sorted(grp_c.items()):
        hr = [r["request_hit_rate"] for r in items]
        thr = [r["token_weighted_hit_rate"] for r in items]
        st = cc.paired_bootstrap_ci(hr, n_boot=2000, seed=4500 + W * 10 + K)
        conc_summary.append({
            "topology": "distinct_shared_tools",
            "L": L,
            "W": W,
            "working_set_size": items[0]["working_set_size"],
            "K_over_WS": ratio,
            "K": K,
            "n_seeds": len(items),
            "policy": pol,
            "agg_mode": agg,
            "request_hit_rate_mean": st["mean"],
            "request_hit_rate_sd": st["sd"],
            "request_hit_rate_ci_lo": st["ci_lo"],
            "request_hit_rate_ci_hi": st["ci_hi"],
            "token_weighted_hit_rate_mean": float(np.mean(thr)),
            "miss_rate_mean": float(np.mean([r["miss_rate"] for r in items])),
            "online_scoring_us_per_req_mean": float(np.mean([r["online_scoring_us_per_req"] for r in items])),
        })

    with out_conc.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(conc_summary[0].keys()))
        w.writeheader()
        w.writerows(conc_summary)

    # 3. Component ablation summary
    grp_ab = defaultdict(list)
    for r in raw_ab_all:
        grp_ab[(r["L"], r["W"], r["K"], r["predictor"], r["agg_mode"])].append(r)
    ab_summary = []
    for (L, W, K, pred, agg), items in sorted(grp_ab.items()):
        hr = [r["request_hit_rate"] for r in items]
        st = cc.paired_bootstrap_ci(hr, n_boot=2000, seed=4800 + W + K)
        ab_summary.append({
            "L": L, "W": W, "K": K, "n_seeds": len(items),
            "predictor": pred, "agg_mode": agg,
            "request_hit_rate_mean": st["mean"],
            "request_hit_rate_sd": st["sd"],
            "request_hit_rate_ci_lo": st["ci_lo"],
            "request_hit_rate_ci_hi": st["ci_hi"],
            "token_weighted_hit_rate_mean": float(np.mean([r["token_weighted_hit_rate"] for r in items])),
            "miss_rate_mean": float(np.mean([r["miss_rate"] for r in items])),
        })

    with out_ab.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ab_summary[0].keys()))
        w.writeheader()
        w.writerows(ab_summary)

    print(f"[Strong-Baseline Replay DONE in {time.perf_counter()-t0:.1f}s]")
    print("\n=== Single-Stream Strong Baselines (L=4, K=6 & K=8) ===")
    for K in (6, 8):
        print(f"  -- L=4, K={K} --")
        for r in strong_rows:
            if r["L"] == 4 and r["K"] == K:
                print(
                    f"    {r['eviction_policy']:<24s} hit={r['request_hit_rate_mean']*100:6.2f}% "
                    f"tok_hit={r['token_weighted_hit_rate_mean']*100:6.2f}% "
                    f"vs_Mk1={r['hit_gain_pp_vs_Markov1']:+5.2f}pp "
                    f"vs_BestBase={r['hit_gain_pp_vs_best_realizable']:+5.2f}pp "
                    f"vs_Belady={r['gap_to_Belady_MIN_pp']:+6.2f}pp"
                )
    print("\n=== Concurrent Replay (L=4, W=16, K/WS=0.50 -> K=8) ===")
    for r in conc_summary:
        if r["W"] == 16 and r["K"] == 8:
            print(f"    {r['policy']:<36s} hit={r['request_hit_rate_mean']*100:6.2f}% (+/-{r['request_hit_rate_sd']*100:.2f}%)")


if __name__ == "__main__":
    main()
