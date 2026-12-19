#!/usr/bin/env python3
"""Experiment 2: Clone Count Ablation (c in {1..16}, L in {1..8}, N_train in {60, 600})
& Branch-Count Rank Ablation (B in {2, 3, 4, 6, 8}).

Reports Exit Top-1, Multiclass Brier, NLL, Exact Population Metrics, Train-Test Gap,
Effective Clone Utilization (exp(H(Z_L)) & active clones > 2%), Duplicate Clone Rate,
Training Time, Serialized Size, and Online Filtering Latency.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
EXT_ROOT = SCRIPTS_DIR.parent
RES_DIR = EXT_ROOT / "results"
sys.path.insert(0, str(SCRIPTS_DIR))
import corridor_core as cc

C_LIST = [1, 2, 3, 4, 5, 6, 8, 12, 16]
L_LIST = [1, 2, 3, 4, 6, 8]
N_TRAIN_LIST = [60, 600]
B_ABL_LIST = [2, 3, 4, 6, 8]


def _clone_metrics(model: cc.ClonedHMMModel, domains, shared, Q_true):
    mi_info = cc.compute_corridor_mutual_information(model, domains, shared)
    post_last = mi_info["posteriors"][-1]  # (B, c)
    occ_last = np.array(mi_info["occupancies"][-1], dtype=np.float64)
    active_clones = int(np.sum(occ_last > 0.02))
    eff_clones = float(mi_info["eff_clones"][-1])
    mi_exit = float(mi_info["mi_bits"][-1])

    # Duplicate clone detection: how many active clones emit nearly identical exit distributions
    # (pairwise L1 distance < 0.1 on Analyst probabilities among active clones)
    s_last = model._ids[shared[-1]]
    c = model.clones
    a_ids = [model._ids[f"Analyst_{d}"] for d in domains if f"Analyst_{d}" in model._ids]
    active_idx = [k for k in range(c) if occ_last[k] > 0.02]
    exit_dists = []
    for k in active_idx:
        row = model.transition[s_last * c + k].reshape(model.n_agents, c).sum(axis=1)
        exit_dists.append(np.array([row[i] for i in a_ids], dtype=np.float64))
    dup_clones = 0
    for i in range(len(exit_dists)):
        for j in range(i):
            if float(np.sum(np.abs(exit_dists[i] - exit_dists[j]))) < 0.15:
                dup_clones += 1
                break
    return {
        "active_clones": active_clones,
        "eff_clones": eff_clones,
        "dup_clones": dup_clones,
        "mi_exit_bits": mi_exit,
        "max_occ": float(np.max(occ_last)),
    }


def _run_c_ablation_seed(args):
    data_seed, n_train, n_test, restarts, iters = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    events = cc.sample_paired_branch_events(n_train, n_test, n_branches=4, correct_prob=0.9, seed=20000 + data_seed)
    rows = []
    for L in L_LIST:
        ds = cc.materialize_protocol_b(events, corridor_len=L, n_branches=4)
        train, test = ds["train"], ds["test"]
        vocab, domains = ds["train_vocab"], ds["domains"]
        shared = [f"SharedTool_{i+1}" for i in range(L)]
        ep_fn = lambda seq, ep=L: ep
        for c in C_LIST:
            t0 = time.perf_counter()
            best_m, _ = cc.fit_cloned_hmm_restarts(
                train, vocab, clones=c, iterations=iters, restarts=restarts,
                smoothing=0.05, init_mode="dirichlet_1.0",
                base_init_seed=700000 + data_seed * 10000 + L * 500 + c * 17 + n_train,
            )
            train_s = time.perf_counter() - t0

            ev_tr = cc.eval_cloned_hmm_fast(best_m, train, exit_pos_fn=ep_fn)
            ev_te = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
            pred_full = best_m.exit_full_next_matrix(domains, shared)
            pop = cc.eval_exact_population_exit(pred_full, vocab, domains, Q_true)
            th = cc.exact_theory_brier_bound(4, c, 0.9)
            cm = _clone_metrics(best_m, domains, shared, Q_true)

            # Quick micro-benchmark for online update_block (200 steps)
            idxs = [best_m._ids[r] for r in test[0]]
            tb0 = time.perf_counter()
            for _ in range(40):
                pb = None
                pi = None
                for idx in idxs:
                    pb = best_m.update_block(pi, pb, idx)
                    pi = idx
            filt_us = (time.perf_counter() - tb0) / (40 * len(idxs)) * 1e6
            param_bytes = int((best_m.initial.size + best_m.transition.size) * 8)

            rows.append({
                "exp": "clone_ablation", "B": 4, "data_seed": data_seed, "n_train": n_train,
                "L": L, "c": c,
                "train_exit_top1": ev_tr["exit_top1"], "train_exit_brier": ev_tr["exit_brier"],
                "test_exit_top1": ev_te["exit_top1"], "test_exit_brier": ev_te["exit_brier"],
                "test_exit_nll": ev_te["exit_nll"],
                "gen_gap_brier": ev_te["exit_brier"] - ev_tr["exit_brier"],
                "gen_gap_top1": ev_tr["exit_top1"] - ev_te["exit_top1"],
                **pop,
                "theory_brier_bound": th["bs_bound"],
                "brier_excess": pop["pop_exit_brier"] - th["bs_bound"],
                **cm,
                "train_time_s": train_s,
                "param_bytes": param_bytes,
                "filter_us": filt_us,
            })
    return rows


def _run_branch_ablation_seed(args):
    data_seed, B, n_train, n_test, restarts, iters = args
    Q_true = cc.protocol_b_true_Q(B, 0.9)
    events = cc.sample_paired_branch_events(n_train, n_test, n_branches=B, correct_prob=0.9, seed=30000 + B * 1000 + data_seed)
    c_grid = sorted(set([1, 2, 3, 4, max(1, B - 1), B, B + 2]))
    rows = []
    for L in (2, 4):
        ds = cc.materialize_protocol_b(events, corridor_len=L, n_branches=B)
        train, test = ds["train"], ds["test"]
        vocab, domains = ds["train_vocab"], ds["domains"]
        shared = [f"SharedTool_{i+1}" for i in range(L)]
        ep_fn = lambda seq, ep=L: ep
        for c in c_grid:
            best_m, _ = cc.fit_cloned_hmm_restarts(
                train, vocab, clones=c, iterations=iters, restarts=restarts,
                smoothing=0.05, init_mode="dirichlet_1.0",
                base_init_seed=800000 + B * 50000 + data_seed * 1000 + L * 100 + c * 13,
            )
            ev_te = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
            pred_full = best_m.exit_full_next_matrix(domains, shared)
            pop = cc.eval_exact_population_exit(pred_full, vocab, domains, Q_true)
            th = cc.exact_theory_brier_bound(B, c, 0.9)
            cm = _clone_metrics(best_m, domains, shared, Q_true)
            # Also check rank of Q_hat
            Q_hat = best_m.exit_conditional_matrix(domains, shared)
            svals = np.linalg.svd(Q_hat, compute_uv=False)
            num_rank = int(np.sum(svals > 1e-3))
            rows.append({
                "exp": "branch_ablation", "B": B, "data_seed": data_seed, "n_train": n_train,
                "L": L, "c": c,
                "test_exit_top1": ev_te["exit_top1"], "test_exit_brier": ev_te["exit_brier"],
                "test_exit_nll": ev_te["exit_nll"],
                **pop,
                "theory_brier_bound": th["bs_bound"],
                "brier_excess": pop["pop_exit_brier"] - th["bs_bound"],
                "qhat_num_rank": num_rank,
                **cm,
            })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--restarts", type=int, default=10)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    raw_c_csv = RES_DIR / "exp2_clone_raw.csv"
    sum_c_csv = RES_DIR / "exp2_clone_summary.csv"
    raw_b_csv = RES_DIR / "exp2_branch_raw.csv"
    sum_b_csv = RES_DIR / "exp2_branch_summary.csv"

    if args.resume and sum_c_csv.exists() and sum_b_csv.exists():
        print(f"[SKIP] Exp 2 outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    tasks_c = [(s, nt, args.n_test, args.restarts, args.iters) for nt in N_TRAIN_LIST for s in range(args.seeds)]
    tasks_b = [(s, B, 600, args.n_test, args.restarts, args.iters) for B in B_ABL_LIST for s in range(args.seeds)]

    rows_c, rows_b = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_run_c_ablation_seed, tasks_c):
            rows_c.extend(res)
        for res in pool.map(_run_branch_ablation_seed, tasks_b):
            rows_b.extend(res)

    def dump(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump(raw_c_csv, rows_c)
    dump(raw_b_csv, rows_b)

    def summarize(rows, key_cols, metrics):
        grp = {}
        for r in rows:
            grp.setdefault(tuple(r[k] for k in key_cols), []).append(r)
        out = []
        for key, items in sorted(grp.items()):
            rec = dict(zip(key_cols, key))
            rec["n_seeds"] = len(items)
            for m in metrics:
                st = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
                rec[f"{m}_mean"] = st["mean"]
                rec[f"{m}_sd"] = st["sd"]
                rec[f"{m}_ci_lo"] = st["ci_lo"]
                rec[f"{m}_ci_hi"] = st["ci_hi"]
            out.append(rec)
        return out

    sum_c = summarize(
        rows_c, ["n_train", "L", "c"],
        ["pop_exit_top1", "pop_exit_brier", "pop_exit_nll", "test_exit_top1", "test_exit_brier",
         "gen_gap_brier", "theory_brier_bound", "brier_excess", "active_clones", "eff_clones",
         "dup_clones", "mi_exit_bits", "train_time_s", "param_bytes", "filter_us"],
    )
    sum_b = summarize(
        rows_b, ["B", "L", "c"],
        ["pop_exit_top1", "pop_exit_brier", "theory_brier_bound", "brier_excess", "qhat_num_rank", "eff_clones", "mi_exit_bits"],
    )
    dump(sum_c_csv, sum_c)
    dump(sum_b_csv, sum_b)
    (RES_DIR / "exp2_config.json").write_text(json.dumps({
        "experiment": "exp2_clone_and_branch_ablation",
        "seeds": args.seeds, "n_test": args.n_test, "restarts": args.restarts,
        "iters": args.iters, "c_list": C_LIST, "L_list": L_LIST, "B_list": B_ABL_LIST,
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2) + "\n")

    print(f"[Exp 2 DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Preview: B=4, N_train=600, L=4 Clone Ablation vs Theory Brier Bound ===")
    for r in sum_c:
        if r["n_train"] == 600 and r["L"] == 4:
            print(f"  c={r['c']:2d}: PopTop1={r['pop_exit_top1_mean']*100:5.2f}% | PopBrier={r['pop_exit_brier_mean']:.4f} (Theory={r['theory_brier_bound_mean']:.4f}) | EffClones={r['eff_clones_mean']:.2f} | MI={r['mi_exit_bits_mean']:.3f} bits")


if __name__ == "__main__":
    main()
