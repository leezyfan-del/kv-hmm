#!/usr/bin/env python3
"""Audit v2 — Section IX: Rigorous Error Decomposition & EM Optimization Diagnostics.

Tests Hypotheses H1-H4 across c in {4, 5, 6, 8} and N_train in {60, 600, 5000} (25 seeds):
  1. Verifies exact algebraic cross-term identity:
       R(Q_EM) - R(Q_emp) = (1/B)||Q_EM - Q_emp||_F^2 + (2/B)<Q_EM - Q_emp, Q_emp - Q>_F
     and counts how often R(Q_EM) - R(Q_emp) < 0 (showing why population Brier diff is NOT
     a nonnegative optimization gap!).
  2. Computes BOTH:
     (a) Conditional exit KL likelihood gap: ell_emp - ell_EM = sum_i n_i KL(Q_emp[i,:] || Q_EM[i,:]) >= 0
     (b) Full-trajectory regularized MAP-EM objective gap: J_MAP(explicit_emp) - J_MAP(EM),
         where explicit_emp is a valid feasible Cloned HMM (c>=4) encoding Q_emp!
  3. Saves direct mechanistic comparison of failed vs successful c=4 runs:
     transition matrices, clone posteriors, clone occupancies, pairwise branch-conditioned
     posterior distances, effective rank, MI, and EM log-likelihood trajectories.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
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


def construct_feasible_emp_cloned_hmm(L: int, B: int, c: int, counts: np.ndarray, smoothing: float = 0.05) -> cc.ClonedHMMModel:
    """Construct the exact feasible MAP-EM Cloned HMM (with c >= B clones and identical
    pseudocount smoothing/S) corresponding to the 1-to-1 branch-to-clone assignment on
    the actual training counts `counts[b, y]` (right-censored terminal Summary rows),
    enabling exact apples-to-apples comparison on the SAME full-trajectory log-likelihood
    and MAP-EM objective that Baum-Welch optimizes.
    """
    domains = cc.branch_names(B)
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    agents = sorted(
        [f"Planner_{d}" for d in domains]
        + shared
        + [f"Analyst_{d}" for d in domains]
        + [f"Summary_{d}" for d in domains]
    )
    ids = {a: i for i, a in enumerate(agents)}
    n_a = len(agents)
    size = n_a * c
    pseudo = smoothing / size
    n_b = counts.sum(axis=1)
    n_y = counts.sum(axis=0)

    initial = np.full(size, pseudo, dtype=np.float64)
    trans = np.full((size, size), pseudo, dtype=np.float64)
    for b, d in enumerate(domains):
        p_id = ids[f"Planner_{d}"]
        s0_id = ids[shared[0]]
        initial[p_id * c + 0] += float(n_b[b])
        trans[p_id * c + 0, s0_id * c + b] += float(n_b[b])
    for l_idx in range(L - 1):
        sl_id = ids[shared[l_idx]]
        sn_id = ids[shared[l_idx + 1]]
        for b in range(B):
            trans[sl_id * c + b, sn_id * c + b] += float(n_b[b])
    s_last = ids[shared[-1]]
    for b in range(B):
        for j, d in enumerate(domains):
            a_id = ids[f"Analyst_{d}"]
            trans[s_last * c + b, a_id * c + 0] += float(counts[b, j])
    for j, d in enumerate(domains):
        a_id = ids[f"Analyst_{d}"]
        u_id = ids[f"Summary_{d}"]
        trans[a_id * c + 0, u_id * c + 0] += float(n_y[j])
        # Summary_d is right-censored (no outgoing training transitions -> uniform pseudo row, matching Baum-Welch)

    initial /= initial.sum()
    trans /= trans.sum(axis=-1, keepdims=True)
    return cc.ClonedHMMModel(agents, c, initial, trans)


def map_em_objective(model: cc.ClonedHMMModel, encoded_weighted, smoothing: float = 0.05) -> float:
    """Exact regularized MAP-EM log-posterior objective (up to constant):
    log P(D | theta) + (smoothing / size) * (sum log pi + sum log T).
    """
    ll = model.sequence_log_likelihood(encoded_weighted)
    pseudo = smoothing / model.size
    reg = pseudo * (float(np.sum(np.log(np.maximum(1e-300, model.initial)))) + float(np.sum(np.log(np.maximum(1e-300, model.transition)))))
    return ll + reg


def _diagnose_seed(args):
    data_seed, nt = args
    B, L = 4, 4
    Q_true = cc.protocol_b_true_Q(B, 0.9)
    domains = cc.branch_names(B)
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    ev = cc.sample_paired_branch_events(nt, 100, B, 0.9, seed=410000 + nt * 100 + data_seed)
    ds = cc.materialize_protocol_b(ev, L, B)
    train, vocab = ds["train"], ds["train_vocab"]
    ids = {a: i for i, a in enumerate(vocab)}
    enc_w = cc._aggregate_sequences(train, ids)

    # Branch counts n_i and empirical exit matrix Q_emp
    counts = np.zeros((B, B), dtype=np.float64)
    for b, y in ev["train"]:
        counts[b, y] += 1.0
    n_i = counts.sum(axis=1)
    Q_emp = np.zeros((B, B), dtype=np.float64)
    for b in range(B):
        Q_emp[b] = (counts[b] / n_i[b]) if n_i[b] > 0 else np.full(B, 1.0 / B)

    r_bayes = 1.0 - float(np.sum(Q_true[0] ** 2))
    R_emp = r_bayes + float(np.sum((Q_emp - Q_true) ** 2)) / B
    top1_emp = float(np.mean([Q_true[b, int(np.argmax(Q_emp[b]))] for b in range(B)]))

    # Conditional log-likelihood of saturated Q_emp: sum_{i,j} counts[i,j] * log Q_emp[i,j]
    eps = 1e-15
    ell_emp = float(np.sum(np.where(counts > 0, counts * np.log(np.maximum(eps, Q_emp)), 0.0)))

    rows = []
    case_studies = []
    for c in (4, 5, 6, 8):
        # Reference feasible Cloned HMM encoding exact MAP-EM counts (using same smoothing)
        ref_emp_m = construct_feasible_emp_cloned_hmm(L, B, c, counts, smoothing=0.05)
        ref_ll = ref_emp_m.sequence_log_likelihood(enc_w)
        ref_map = map_em_objective(ref_emp_m, enc_w, smoothing=0.05)

        best_m, all_ms = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=c, iterations=150, restarts=10,
            smoothing=0.05, init_mode="dirichlet_1.0",
            base_init_seed=4100000 + data_seed * 20000 + nt * 100 + c * 17,
            tol=1e-7, record_curve=(c == 4 and nt == 600 and data_seed < 5),
        )
        Q_em_raw = best_m.exit_conditional_matrix(domains, shared)
        Q_em = Q_em_raw / np.maximum(eps, Q_em_raw.sum(axis=1, keepdims=True))
        R_em_cond = r_bayes + float(np.sum((Q_em - Q_true) ** 2)) / B
        pop_full = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
        top1_em = pop_full["pop_exit_top1"]

        # Exact algebraic cross-term identity verification:
        # R(Q_EM) - R(Q_emp) == (1/B)||Q_EM - Q_emp||_F^2 + (2/B)<Q_EM - Q_emp, Q_emp - Q_true>_F
        fro2 = float(np.sum((Q_em - Q_emp) ** 2)) / B
        cross = 2.0 * float(np.sum((Q_em - Q_emp) * (Q_emp - Q_true))) / B
        diff_cond = R_em_cond - R_emp
        assert abs(diff_cond - (fro2 + cross)) < 1e-12, f"Cross-term identity mismatch: {diff_cond} vs {fro2 + cross}"

        # Conditional exit KL likelihood gap: sum_i n_i KL(Q_emp[i] || Q_EM[i]) == ell_emp - ell_EM >= 0
        ell_em = float(np.sum(np.where(counts > 0, counts * np.log(np.maximum(eps, Q_em)), 0.0)))
        kl_gap = ell_emp - ell_em
        kl_direct = 0.0
        for b in range(B):
            for j in range(B):
                if Q_emp[b, j] > 0:
                    kl_direct += n_i[b] * Q_emp[b, j] * math.log(Q_emp[b, j] / max(eps, Q_em[b, j]))
        assert abs(kl_gap - kl_direct) < 1e-9

        # Full-trajectory likelihood & MAP-EM objective gap vs feasible explicit Q_emp construction
        em_full_ll = best_m.sequence_log_likelihood(enc_w)
        em_full_map = map_em_objective(best_m, enc_w, smoothing=0.05)

        mi_info = cc.compute_corridor_mutual_information(best_m, domains, shared)
        post_last = mi_info["posteriors"][-1]  # (B, c)
        # Pairwise branch-conditioned posterior L1 distances at exit (min across 6 branch pairs -> detects clone collision!)
        pair_l1 = [float(np.sum(np.abs(post_last[i] - post_last[j]))) for i in range(B) for j in range(i + 1, B)]
        svals = np.linalg.svd(Q_em, compute_uv=False)
        eff_rank = float(np.exp(-np.sum((svals / svals.sum()) * np.log(np.maximum(1e-15, svals / svals.sum())))))
        num_rank = int(np.sum(svals > 0.05))

        rows.append({
            "data_seed": data_seed, "N_train": nt, "c": c,
            "R_emp": R_emp, "R_em_cond": R_em_cond, "R_em_full": pop_full["pop_exit_brier"],
            "R_diff_cond": diff_cond, "R_diff_negative": int(diff_cond < 0.0),
            "fro_term": fro2, "cross_term": cross,
            "fro_dist": float(np.linalg.norm(Q_em - Q_emp, "fro")),
            "ell_emp": ell_emp, "ell_em": ell_em,
            "cond_kl_gap": kl_gap, "cond_kl_per_traj": kl_gap / nt,
            "full_ll_ref_minus_em": ref_ll - em_full_ll,
            "full_map_ref_minus_em": ref_map - em_full_map,
            "top1_emp": top1_emp, "top1_em": top1_em, "top1_diff": top1_em - top1_emp,
            "near_mle_success": int(kl_gap / nt < 0.02),
            "min_pair_post_l1": min(pair_l1),
            "mean_pair_post_l1": float(np.mean(pair_l1)),
            "eff_rank": eff_rank, "num_rank": num_rank,
            "mi_exit_bits": float(mi_info["mi_bits"][-1]),
            "eff_clones": float(mi_info["eff_clones"][-1]),
        })

        # Save concrete failed vs successful c=4 mechanistic case studies (N=600)
        if c == 4 and nt == 600 and data_seed < 5:
            case_studies.append({
                "data_seed": data_seed,
                "status": "SUCCESS" if (kl_gap / nt < 0.02) else "FAILED_LOCAL_OPT",
                "pop_top1": top1_em, "pop_brier": pop_full["pop_exit_brier"],
                "cond_kl_per_traj": kl_gap / nt,
                "full_ll_ref_minus_em": ref_ll - em_full_ll,
                "mi_by_pos": mi_info["mi_bits"],
                "occ_exit": mi_info["occupancies"][-1],
                "post_exit_4x4": post_last.tolist(),
                "Q_em_4x4": Q_em.tolist(),
                "Q_emp_4x4": Q_emp.tolist(),
                "min_pair_post_l1": min(pair_l1),
                "eff_rank": eff_rank,
                "ll_history_best": best_m.ll_history,
                "s1_to_s2_block_4x4": best_m.transition[
                    ids["SharedTool_1"]*4:(ids["SharedTool_1"]+1)*4,
                    ids["SharedTool_2"]*4:(ids["SharedTool_2"]+1)*4,
                ].tolist(),
                "s3_to_s4_block_4x4": best_m.transition[
                    ids["SharedTool_3"]*4:(ids["SharedTool_3"]+1)*4,
                    ids["SharedTool_4"]*4:(ids["SharedTool_4"]+1)*4,
                ].tolist(),
            })
    return rows, case_studies


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=25)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    out_csv = V2_RES / "empirical_optimization_gap.csv"
    case_json = V2_RES / "c4_mechanistic_cases.json"
    if args.resume and out_csv.exists() and case_json.exists():
        print("[SKIP] optimization diagnostics already exist (--resume).")
        return

    t0 = time.perf_counter()
    tasks = [(s, nt) for nt in (60, 600, 5000) for s in range(args.seeds)]
    all_rows, all_cases = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rs, cs in pool.map(_diagnose_seed, tasks):
            all_rows.extend(rs)
            all_cases.extend(cs)

    with (V2_RES / "empirical_optimization_gap_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    grp = {}
    for r in all_rows:
        grp.setdefault((r["N_train"], r["c"]), []).append(r)

    sum_rows = []
    for (nt, c), items in sorted(grp.items()):
        rec = {"N_train": nt, "c": c, "n_seeds": len(items)}
        for m in ("R_emp", "R_em_cond", "R_em_full", "R_diff_cond", "R_diff_negative", "fro_term", "cross_term",
                  "fro_dist", "cond_kl_gap", "cond_kl_per_traj", "full_ll_ref_minus_em", "full_map_ref_minus_em",
                  "near_mle_success", "min_pair_post_l1", "eff_rank", "mi_exit_bits"):
            st = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
            rec[f"{m}_mean"] = st["mean"]
            rec[f"{m}_sd"] = st["sd"]
            rec[f"{m}_ci_lo"] = st["ci_lo"]
            rec[f"{m}_ci_hi"] = st["ci_hi"]
        sum_rows.append(rec)

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)
    case_json.write_text(json.dumps(all_cases, indent=2) + "\n")

    print(f"[EM Optimization Diagnostics DONE in {time.perf_counter() - t0:.1f}s]")
    for r in sum_rows:
        print(
            f"  N={r['N_train']:4d} c={r['c']}: KL/traj={r['cond_kl_per_traj_mean']:.4f} | "
            f"Fro={r['fro_dist_mean']:.4f} | nearMLE={r['near_mle_success_mean']*100:5.1f}% | "
            f"R_diff={r['R_diff_cond_mean']:+.5f} (neg={r['R_diff_negative_mean']*100:4.0f}%) | "
            f"minPairL1={r['min_pair_post_l1_mean']:.3f} | MI={r['mi_exit_bits_mean']:.3f}"
        )


if __name__ == "__main__":
    main()
