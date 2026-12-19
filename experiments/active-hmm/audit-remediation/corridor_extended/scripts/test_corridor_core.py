#!/usr/bin/env python3
"""Unit & mathematical sanity tests for corridor_core.py."""
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import corridor_core as cc


def test_weighted_em_matches_runtime_agent_policy():
    """Verify trajectory-aggregated EM matches runtime AgentDistanceHMM.fit() to < 1e-11."""
    ap_mod, _ = cc.load_runtime_agent_policy()
    events = cc.sample_paired_branch_events(60, 40, n_branches=4, correct_prob=0.9, seed=7)
    ds = cc.materialize_protocol_b(events, corridor_len=1, n_branches=4)
    rt = ap_mod.AgentDistanceHMM.fit(ds["train"], clones=4, iterations=20, smoothing=0.1)
    fast = cc.fit_cloned_hmm_single(
        ds["train"], ds["train_vocab"], clones=4, iterations=20,
        smoothing=0.1, init_mode="predecessor_det", init_seed=0, tol=0.0,
    )
    assert rt.agents == fast.agents
    assert np.allclose(rt.initial, fast.initial, atol=1e-11, rtol=1e-11)
    assert np.allclose(rt.transition, fast.transition, atol=1e-11, rtol=1e-11)
    print("[PASS] test_weighted_em_matches_runtime_agent_policy")


def test_block_filtering_matches_full_filtering():
    events = cc.sample_paired_branch_events(60, 40, n_branches=4, correct_prob=0.9, seed=11)
    ds = cc.materialize_protocol_b(events, corridor_len=3, n_branches=4)
    m = cc.fit_cloned_hmm_single(ds["train"], ds["train_vocab"], clones=4, iterations=25, init_mode="dirichlet_1.0", init_seed=9)
    for seq in ds["test"][:10]:
        full_p = None
        blk_p = None
        prev_idx = None
        for role in seq[:-1]:
            full_p = m.update(full_p, role)
            idx = m._ids[role]
            blk_p = m.update_block(prev_idx, blk_p, idx)
            prev_idx = idx
            assert np.allclose(full_p[idx * 4 : (idx + 1) * 4], blk_p, atol=1e-14)
            assert np.allclose(m.predict_next(full_p), m.predict_next_from_block(idx, blk_p), atol=1e-14)
    print("[PASS] test_block_filtering_matches_full_filtering")


def test_first_hit_recursion_vs_bruteforce_enumeration():
    """Brute-force enumerate all 4-step paths on a 3-agent, 2-clone HMM (6 states)."""
    rng = np.random.default_rng(123)
    agents = ["A", "B", "C"]
    c = 2
    size = len(agents) * c
    init = rng.dirichlet(np.ones(size))
    trans = rng.dirichlet(np.ones(size), size=size)
    m = cc.ClonedHMMModel(agents, c, init, trans)
    H = 4
    tables = m.first_hit_tables(H)  # (H, size, n_agents)

    # Brute-force enumerate all paths of length H starting from each state s
    for s in range(size):
        hit_counts = np.zeros((H, len(agents)), dtype=np.float64)
        # DFS over paths (s, s1, ..., sH)
        stack = [(s, 0, 1.0, set())]
        while stack:
            cur, depth, prob, visited_agents = stack.pop()
            if depth == H:
                continue
            for nxt in range(size):
                p2 = prob * trans[cur, nxt]
                a_nxt = nxt // c
                if a_nxt not in visited_agents:
                    # First visit to a_nxt occurs at step depth+1 -> contributes to CDF for h >= depth+1
                    hit_counts[depth:, a_nxt] += p2
                new_vis = visited_agents | {a_nxt}
                if depth + 1 < H:
                    stack.append((nxt, depth + 1, p2, new_vis))
        err = float(np.max(np.abs(tables[:, s, :] - hit_counts)))
        assert err < 1e-12, f"First-hit mismatch for state {s}: {err}"
    print("[PASS] test_first_hit_recursion_vs_bruteforce_enumeration (max_err < 1e-12)")


def test_explicit_optimal_brier_and_mi_bounds():
    """Verify Proposition 2 & 3: explicit construction hits exact Eckart-Young Brier bound."""
    for B in (2, 3, 4, 6):
        Q = cc.protocol_b_true_Q(B, correct_prob=0.9)
        for L in (1, 4, 8):
            shared = [f"SharedTool_{i+1}" for i in range(L)]
            domains = cc.branch_names(B)
            for c in range(1, B + 2):
                th = cc.exact_theory_brier_bound(B, c, correct_prob=0.9)
                m = cc.construct_explicit_optimal_cloned_hmm(L, B, c, correct_prob=0.9)
                pred_full = m.exit_full_next_matrix(domains, shared)
                pop = cc.eval_exact_population_exit(pred_full, m.agents, domains, Q)
                assert abs(pop["pop_exit_brier"] - th["bs_bound"]) < 1e-8, (
                    f"B={B}, L={L}, c={c}: got {pop['pop_exit_brier']} vs {th['bs_bound']}"
                )
                if c >= B:
                    mi = cc.compute_corridor_mutual_information(m, domains, shared)
                    assert all(abs(v - math.log2(B)) < 1e-6 for v in mi["mi_bits"])
    print("[PASS] test_explicit_optimal_brier_and_mi_bounds (B in {2,3,4,6}, L in {1,4,8})")


def test_paired_protocol_and_fixed_window_limit():
    """Verify paired events across L and Proposition 1 (Markov-k loses branch info for L >= k)."""
    events = cc.sample_paired_branch_events(600, 1000, n_branches=4, correct_prob=0.9, seed=42)
    Q = cc.protocol_b_true_Q(4, 0.9)
    for L in (1, 2, 3, 4):
        ds = cc.materialize_protocol_b(events, corridor_len=L, n_branches=4)
        shared = [f"SharedTool_{i+1}" for i in range(L)]
        # Markov-k with k <= L must give identical exit distribution across all 4 entry branches
        for k in (1, L):
            mk = cc.SparseMarkovModel(k, ds["train_vocab"], smoothing=0.05).fit(ds["train"])
            rows = np.array([mk.predict_next_vec([f"Planner_{d}"] + shared) for d in ds["domains"]])
            assert np.allclose(rows[0], rows[1], atol=1e-14)
            assert np.allclose(rows[0], rows[2], atol=1e-14)
            pop = cc.eval_exact_population_exit(rows, ds["train_vocab"], ds["domains"], Q)
            assert abs(pop["pop_exit_top1"] - 0.25) < 1e-12
            assert pop["pop_exit_brier"] >= 0.75 - 1e-12
        # Markov-(L+1) sees Planner_b -> recovers near-optimal accuracy
        mk_opt = cc.SparseMarkovModel(L + 1, ds["train_vocab"], smoothing=0.05).fit(ds["train"])
        rows_opt = np.array([mk_opt.predict_next_vec([f"Planner_{d}"] + shared) for d in ds["domains"]])
        pop_opt = cc.eval_exact_population_exit(rows_opt, ds["train_vocab"], ds["domains"], Q)
        assert pop_opt["pop_exit_top1"] == 0.9
    print("[PASS] test_paired_protocol_and_fixed_window_limit")


if __name__ == "__main__":
    test_weighted_em_matches_runtime_agent_policy()
    test_block_filtering_matches_full_filtering()
    test_first_hit_recursion_vs_bruteforce_enumeration()
    test_explicit_optimal_brier_and_mi_bounds()
    test_paired_protocol_and_mi = None
    test_paired_protocol_and_fixed_window_limit()
    print("ALL UNIT TESTS PASSED!")
