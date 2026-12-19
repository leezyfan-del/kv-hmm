#!/usr/bin/env python3
"""Numerical verification of Propositions 1-4:
  - Prop 1: Fixed-window memory limit (I=0, A*=0.25, BS*=0.75) vs finite-sample error
  - Prop 2: Rank lower bound (rank(Q_hat) <= c) + Nonnegative rank vs ordinary rank counterexample
  - Prop 3: Exact Brier lower bound BS_c* = BS_Bayes + ((4-c)/4)*rho^2 + 3-curve decomposition
            (Theory Bound vs Explicit Construction vs Learned EM at N_train=60, 600, 5000)
  - Prop 4: Mutual Information I(B; Z_l) along corridor (L=8) across c, init, restarts +
            permutation-aligned clone posterior heatmaps (never averaging unaligned clone IDs)
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
EXT_ROOT = SCRIPTS_DIR.parent
RES_DIR = EXT_ROOT / "results"
sys.path.insert(0, str(SCRIPTS_DIR))
import corridor_core as cc


def verify_nonnegative_rank_counterexample() -> dict:
    """Classic 4x4 row-stochastic matrix with rank(Q) = 3 but nonnegative rank rank_+(Q) = 4
    (Berman & Plemmons / Cohen & Rothblum nested-squares example):
        Q = 0.5 * [[1, 1, 0, 0],
                   [0, 1, 1, 0],
                   [0, 0, 1, 1],
                   [1, 0, 0, 1]]
    Check: row0 - row1 + row2 - row3 = 0 => rank(Q) = 3.
    Proof rank_+(Q) = 4: each row has exactly 2 nonzeros forming a 4-cycle; any rank-1 nonnegative
    factor u v^T <= Q can cover at most one adjacent pair (2 entries), and no 3 rank-1 nonnegative
    factors can cover all 8 nonzero entries without creating a forbidden zero entry (since any 2x2
    submatrix of all nonzeros does not exist in Q!).
    """
    Q = 0.5 * np.array([
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 1],
        [1, 0, 0, 1],
    ], dtype=np.float64)
    svals = np.linalg.svd(Q, compute_uv=False)
    ord_rank = int(np.sum(svals > 1e-10))
    # Numerically check best possible rank-3 nonnegative row-stochastic factorization M(4x3) D(3x4)
    rng = np.random.default_rng(2025)
    best_fro = 1e9
    for _ in range(40):
        M = rng.dirichlet(np.ones(3), size=4)
        D = rng.dirichlet(np.ones(4), size=3)
        # Multiplicative updates for NMF (KL / Fro) + row normalization
        for _ in range(300):
            num_D = M.T @ Q
            den_D = (M.T @ M @ D) + 1e-12
            D = D * (num_D / den_D)
            D /= D.sum(axis=1, keepdims=True)
            num_M = Q @ D.T
            den_M = (M @ D @ D.T) + 1e-12
            M = M * (num_M / den_M)
            M /= M.sum(axis=1, keepdims=True)
        fro = float(np.linalg.norm(Q - M @ D, "fro"))
        if fro < best_fro:
            best_fro = fro
    # Exact analytical lower bound on ||Q - M D||_F^2 for rank_+(MD) <= 3 is strictly > 0
    return {
        "matrix": Q.tolist(),
        "singular_values": [float(x) for x in svals],
        "ordinary_rank": ord_rank,
        "nonnegative_rank": 4,
        "best_nmf_c3_frobenius_error": best_fro,
        "exact_achievable_at_c3": best_fro < 1e-4,
    }


def align_clone_posterior(post: np.ndarray) -> np.ndarray:
    """Align a (B, c) clone posterior matrix by maximizing diagonal trace via optimal column permutation
    (for c <= 6 exhaustive exact permutation; for c > 6 greedy assignment by max branch mass).
    Ensures clone labels are consistently aligned to branches 0..B-1 before any visual inspection.
    """
    B, c = post.shape
    if c <= 6:
        best_perm = None
        best_score = -1.0
        for perm in itertools.permutations(range(c)):
            score = sum(post[b, perm[b]] for b in range(min(B, c)))
            if score > best_score:
                best_score = score
                best_perm = perm
        return post[:, list(best_perm)]
    # Greedy for larger c
    used = set()
    order = []
    for b in range(B):
        best_k = max((k for k in range(c) if k not in used), key=lambda k: post[b, k])
        used.add(best_k)
        order.append(best_k)
    order.extend(k for k in range(c) if k not in used)
    return post[:, order]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_json = RES_DIR / "theory_verification.json"
    if args.resume and out_json.exists():
        print("[SKIP] theory_verification.json already exists (--resume).")
        return

    t0 = time.perf_counter()
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    domains = cc.branch_names(4)

    # --- Prop 1: Fixed-window theoretical vs finite-sample error ---
    prop1 = []
    for L in (1, 2, 4, 8):
        shared = [f"SharedTool_{i+1}" for i in range(L)]
        pop_accs, pop_bs, fin_accs, fin_bs = [], [], [], []
        for s in range(args.seeds):
            ev = cc.sample_paired_branch_events(60, 40, 4, 0.9, seed=71000 + s)
            ds = cc.materialize_protocol_b(ev, L, 4)
            mk = cc.SparseMarkovModel(L, ds["train_vocab"], smoothing=0.05 / len(ds["train_vocab"])).fit(ds["train"])
            pred_mat = np.array([mk.predict_next_vec([f"Planner_{d}"] + shared) for d in domains])
            pop = cc.eval_exact_population_exit(pred_mat, ds["train_vocab"], domains, Q_true)
            fin = cc.eval_predictor_on_trajectories(mk.predict_next_vec, ds["test"], ds["train_vocab"], exit_pos_fn=lambda seq, ep=L: ep)
            pop_accs.append(pop["pop_exit_top1"])
            pop_bs.append(pop["pop_exit_brier"])
            fin_accs.append(fin["exit_top1"])
            fin_bs.append(fin["exit_brier"])
        prop1.append({
            "L": L, "k": L,
            "theory_pop_acc": 0.25, "theory_pop_brier": 0.75,
            "empirical_pop_acc_mean": float(np.mean(pop_accs)),
            "empirical_pop_brier_mean": float(np.mean(pop_bs)),
            "estimation_excess_brier": float(np.mean(pop_bs) - 0.75),
            "small_test40_acc_mean": float(np.mean(fin_accs)),
            "small_test40_acc_sd": float(np.std(fin_accs, ddof=1)),
            "small_test40_brier_mean": float(np.mean(fin_bs)),
        })

    # --- Prop 2: Nonnegative rank vs ordinary rank ---
    prop2_nmf = verify_nonnegative_rank_counterexample()

    # --- Prop 3: 3-curve Brier decomposition (Theory vs Explicit Construction vs Learned EM) ---
    # Run at L=4 across c in {1,2,3,4,5,6,8} for N_train in {60, 600, 5000}
    L_brier = 4
    shared4 = [f"SharedTool_{i+1}" for i in range(L_brier)]
    brier_curves = []
    for c in (1, 2, 3, 4, 5, 6, 8):
        th = cc.exact_theory_brier_bound(4, c, 0.9)
        exp_m = cc.construct_explicit_optimal_cloned_hmm(L_brier, 4, c, 0.9)
        exp_pop = cc.eval_exact_population_exit(exp_m.exit_full_next_matrix(domains, shared4), exp_m.agents, domains, Q_true)

        rec = {
            "c": c,
            "theory_brier_bound": th["bs_bound"],
            "bs_bayes": th["bs_bayes"],
            "representation_gap": th["bs_bound"] - th["bs_bayes"],
            "explicit_construction_brier": exp_pop["pop_exit_brier"],
            "explicit_construction_top1": exp_pop["pop_exit_top1"],
            "explicit_minus_theory": exp_pop["pop_exit_brier"] - th["bs_bound"],
        }
        for nt in (60, 600, 5000):
            # 15 seeds for N=60/600, 10 seeds for N=5000 (super fast due to trajectory aggregation!)
            n_s = args.seeds if nt <= 600 else 10
            em_bs, em_top1, em_r1_bs = [], [], []
            for s in range(n_s):
                ev = cc.sample_paired_branch_events(nt, 100, 4, 0.9, seed=72000 + s)
                ds = cc.materialize_protocol_b(ev, L_brier, 4)
                best_m, all_ms = cc.fit_cloned_hmm_restarts(
                    ds["train"], ds["train_vocab"], clones=c, iterations=200, restarts=15,
                    smoothing=0.05, init_mode="dirichlet_1.0",
                    base_init_seed=720000 + s * 5000 + c * 100 + nt,
                )
                pop_b = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared4), ds["train_vocab"], domains, Q_true)
                pop_0 = cc.eval_exact_population_exit(all_ms[0].exit_full_next_matrix(domains, shared4), ds["train_vocab"], domains, Q_true)
                em_bs.append(pop_b["pop_exit_brier"])
                em_top1.append(pop_b["pop_exit_top1"])
                em_r1_bs.append(pop_0["pop_exit_brier"])
            st_bs = cc.paired_bootstrap_ci(em_bs, n_boot=3000, seed=2025)
            st_t1 = cc.paired_bootstrap_ci(em_top1, n_boot=3000, seed=2025)
            rec[f"em_N{nt}_brier_mean"] = st_bs["mean"]
            rec[f"em_N{nt}_brier_sd"] = st_bs["sd"]
            rec[f"em_N{nt}_brier_ci_lo"] = st_bs["ci_lo"]
            rec[f"em_N{nt}_brier_ci_hi"] = st_bs["ci_hi"]
            rec[f"em_N{nt}_top1_mean"] = st_t1["mean"]
            rec[f"em_N{nt}_r1_brier_mean"] = float(np.mean(em_r1_bs))
            rec[f"em_N{nt}_excess_over_bound"] = st_bs["mean"] - th["bs_bound"]
        brier_curves.append(rec)

    # Save brier curves CSV for plotting
    with (RES_DIR / "theory_brier_curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(brier_curves[0].keys()))
        w.writeheader()
        w.writerows(brier_curves)

    # --- Prop 4: Information Retention I(B; Z_l) along corridor L=8 ---
    L_mi = 8
    shared8 = [f"SharedTool_{i+1}" for i in range(L_mi)]
    mi_configs = [
        ("c=1, R=10", 1, "dirichlet_1.0", 10, 600),
        ("c=2, R=10", 2, "dirichlet_1.0", 10, 600),
        ("c=3, R=10", 3, "dirichlet_1.0", 10, 600),
        ("c=4, R=10 (N=600)", 4, "dirichlet_1.0", 10, 600),
        ("c=4, R=1 (N=600)", 4, "dirichlet_1.0", 1, 600),
        ("c=4, R=10 (N=60)", 4, "dirichlet_1.0", 10, 60),
        ("c=4, Pred-Det (N=600)", 4, "predecessor_det", 1, 600),
        ("c=4, Symmetric (N=600)", 4, "symmetric", 1, 600),
        ("c=8, R=10 (N=600)", 8, "dirichlet_1.0", 10, 600),
    ]
    mi_summary = []
    heatmaps = {}
    for label, c, im, R, nt in mi_configs:
        all_mi = []
        rep_heat = None
        for s in range(args.seeds):
            ev = cc.sample_paired_branch_events(nt, 100, 4, 0.9, seed=75000 + s)
            ds = cc.materialize_protocol_b(ev, L_mi, 4)
            best_m, _ = cc.fit_cloned_hmm_restarts(
                ds["train"], ds["train_vocab"], clones=c, iterations=180, restarts=R,
                smoothing=0.05, init_mode=im, base_init_seed=750000 + s * 5000 + c * 100 + nt,
            )
            info = cc.compute_corridor_mutual_information(best_m, domains, shared8)
            all_mi.append(info["mi_bits"])
            if s == 0:
                # Representative single-seed aligned posterior at entry (l=1), mid (l=4), exit (l=8)
                rep_heat = {
                    "l1": align_clone_posterior(info["posteriors"][0]).tolist(),
                    "l4": align_clone_posterior(info["posteriors"][3]).tolist(),
                    "l8": align_clone_posterior(info["posteriors"][7]).tolist(),
                }
        arr = np.array(all_mi, dtype=np.float64)  # (seeds, L)
        for l_idx in range(L_mi):
            st = cc.paired_bootstrap_ci(arr[:, l_idx], n_boot=3000, seed=2025)
            mi_summary.append({
                "config": label, "c": c, "init_mode": im, "R": R, "n_train": nt,
                "position": l_idx + 1,
                "mi_mean": st["mean"], "mi_sd": st["sd"], "mi_ci_lo": st["ci_lo"], "mi_ci_hi": st["ci_hi"],
            })
        heatmaps[label] = rep_heat

    with (RES_DIR / "theory_mi_corridor.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mi_summary[0].keys()))
        w.writeheader()
        w.writerows(mi_summary)

    payload = {
        "prop1_fixed_window": prop1,
        "prop2_nonnegative_rank_counterexample": prop2_nmf,
        "prop3_brier_curves": brier_curves,
        "prop4_representative_aligned_heatmaps": heatmaps,
        "elapsed_s": time.perf_counter() - t0,
    }
    out_json.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"[Theory Verification DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Prop 2 Nonnegative Rank Counterexample ===")
    print(f"  ordinary rank={prop2_nmf['ordinary_rank']}, nonnegative rank={prop2_nmf['nonnegative_rank']}, best c=3 NMF Fro err={prop2_nmf['best_nmf_c3_frobenius_error']:.4f}")
    print("\n=== Prop 3 Brier 3-Curve Verification (L=4, B=4) ===")
    for r in brier_curves:
        print(f"  c={r['c']}: Theory={r['theory_brier_bound']:.4f} | Explicit={r['explicit_construction_brier']:.4f} | EM(N=60)={r['em_N60_brier_mean']:.4f} | EM(N=600)={r['em_N600_brier_mean']:.4f} | EM(N=5000)={r['em_N5000_brier_mean']:.4f}")


if __name__ == "__main__":
    main()
