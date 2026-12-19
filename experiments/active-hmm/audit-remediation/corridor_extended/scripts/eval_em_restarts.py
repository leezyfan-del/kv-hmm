#!/usr/bin/env python3
"""Experiment 3: EM Symmetry Breaking, 7 Initializations, Multi-Restart Scaling (R in {1,3,5,10,20}),
Validation-Selection Control, and Equal-Iteration Budget Comparison.

Directly diagnoses why L=4 dropped to 70% in the original 60-sample single-seed run.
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

INIT_MODES = [
    "predecessor_det",     # A: original runtime deterministic predecessor assignment
    "symmetric",           # B: exact symmetric/uniform init
    "uniform_rand",        # C: Uniform(0,1) row-normalized
    "dirichlet_1.0",       # D: row-wise Dirichlet(1.0)
    "dirichlet_0.1",       # E: row-wise Dirichlet(0.1)
    "dirichlet_0.01",      # F: row-wise Dirichlet(0.01)
    "predecessor_jitter",  # G: predecessor assignment + small random jitter
]
R_GRID = [1, 3, 5, 10, 20]
BUDGETS = [
    ("1x150", 1, 150),
    ("1x1500", 1, 1500),
    ("10x150", 10, 150),
    ("5x300", 5, 300),
    ("3x500", 3, 500),
]


def _run_init_seed(args):
    data_seed, L, n_train, n_val, n_test, iters = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    events = cc.sample_paired_branch_events(
        n_train, n_test, n_branches=4, correct_prob=0.9,
        seed=40000 + data_seed, n_val=n_val,
    )
    ds = cc.materialize_protocol_b(events, corridor_len=L, n_branches=4)
    train, val, test = ds["train"], ds["val"], ds["test"]
    vocab, domains = ds["train_vocab"], ds["domains"]
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    ep_fn = lambda seq, ep=L: ep
    ids = {a: i for i, a in enumerate(vocab)}
    val_enc = cc._aggregate_sequences([s for s in val if all(a in ids for a in s)], ids)

    per_restart_rows = []
    agg_r_rows = []
    curves = {}

    for m_idx, init_mode in enumerate(INIT_MODES):
        max_r = 1 if init_mode in ("predecessor_det", "symmetric") else 20
        base_seed = 1200000 + data_seed * 20000 + L * 2000 + m_idx * 200 + n_train
        models = []
        r_metrics = []
        for r in range(max_r):
            t0 = time.perf_counter()
            rec_curve = (data_seed == 0 and L == 4 and r < 5)
            m = cc.fit_cloned_hmm_single(
                train, vocab, clones=4, iterations=iters, smoothing=0.05,
                init_mode=init_mode, init_seed=base_seed + r * 1009, tol=1e-7,
                record_curve=rec_curve,
            )
            elapsed = time.perf_counter() - t0
            ev_te = cc.eval_cloned_hmm_fast(m, test, exit_pos_fn=ep_fn)
            pop = cc.eval_exact_population_exit(m.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
            mi = cc.compute_corridor_mutual_information(m, domains, shared)["mi_bits"][-1]
            vll = m.sequence_log_likelihood(val_enc) if val_enc else float("nan")
            models.append(m)
            rec = {
                "data_seed": data_seed, "L": L, "n_train": n_train, "init_mode": init_mode,
                "restart_idx": r, "train_ll": m.train_ll, "val_ll": vll,
                "iters_run": m.iters_run, "converged": int(m.converged), "time_s": elapsed,
                "test_exit_top1": ev_te["exit_top1"], "test_exit_brier": ev_te["exit_brier"],
                "pop_exit_top1": pop["pop_exit_top1"], "pop_exit_brier": pop["pop_exit_brier"],
                "mi_exit_bits": mi,
                "success_85": int(pop["pop_exit_top1"] >= 0.85),
                "success_brier25": int(pop["pop_exit_brier"] <= 0.25),
            }
            r_metrics.append(rec)
            per_restart_rows.append(rec)
            if rec_curve and m.ll_history:
                curves.setdefault(f"{init_mode}_N{n_train}", []).append(m.ll_history)

        # Prefix best-of-R selection strictly by train LL AND by independent val LL
        for R in R_GRID:
            sub = r_metrics[: min(R, len(r_metrics))]
            best_tr = max(sub, key=lambda x: x["train_ll"])
            best_va = max(sub, key=lambda x: x["val_ll"])
            agg_r_rows.append({
                "data_seed": data_seed, "L": L, "n_train": n_train, "init_mode": init_mode,
                "R": R, "selection": "train_ll",
                "train_ll": best_tr["train_ll"], "val_ll": best_tr["val_ll"],
                "test_exit_top1": best_tr["test_exit_top1"], "test_exit_brier": best_tr["test_exit_brier"],
                "pop_exit_top1": best_tr["pop_exit_top1"], "pop_exit_brier": best_tr["pop_exit_brier"],
                "mi_exit_bits": best_tr["mi_exit_bits"],
                "success_85": best_tr["success_85"],
                "total_time_s": sum(x["time_s"] for x in sub),
                "total_iters": sum(x["iters_run"] for x in sub),
            })
            if init_mode in ("dirichlet_1.0", "dirichlet_0.1", "predecessor_jitter"):
                agg_r_rows.append({
                    "data_seed": data_seed, "L": L, "n_train": n_train, "init_mode": init_mode,
                    "R": R, "selection": "val_ll",
                    "train_ll": best_va["train_ll"], "val_ll": best_va["val_ll"],
                    "test_exit_top1": best_va["test_exit_top1"], "test_exit_brier": best_va["test_exit_brier"],
                    "pop_exit_top1": best_va["pop_exit_top1"], "pop_exit_brier": best_va["pop_exit_brier"],
                    "mi_exit_bits": best_va["mi_exit_bits"],
                    "success_85": best_va["success_85"],
                    "total_time_s": sum(x["time_s"] for x in sub),
                    "total_iters": sum(x["iters_run"] for x in sub),
                })

    return per_restart_rows, agg_r_rows, curves


def _run_budget_seed(args):
    data_seed, L, n_train, n_test = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    events = cc.sample_paired_branch_events(n_train, n_test, n_branches=4, correct_prob=0.9, seed=40000 + data_seed)
    ds = cc.materialize_protocol_b(events, corridor_len=L, n_branches=4)
    train, test = ds["train"], ds["test"]
    vocab, domains = ds["train_vocab"], ds["domains"]
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    ep_fn = lambda seq, ep=L: ep
    rows = []

    for b_idx, (label, R, iters) in enumerate(BUDGETS):
        t0 = time.perf_counter()
        best_m, all_ms = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=4, iterations=iters, restarts=R,
            smoothing=0.05, init_mode="dirichlet_1.0",
            base_init_seed=1900000 + data_seed * 10000 + b_idx * 500 + n_train, tol=1e-8,
        )
        elapsed = time.perf_counter() - t0
        ev_te = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
        pop = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
        mi = cc.compute_corridor_mutual_information(best_m, domains, shared)["mi_bits"][-1]
        rows.append({
            "data_seed": data_seed, "L": L, "n_train": n_train, "budget": label,
            "R": R, "max_iters_per_restart": iters,
            "effective_total_iters": sum(m.iters_run for m in all_ms),
            "converged_restarts": sum(int(m.converged) for m in all_ms),
            "wall_time_s": elapsed,
            "train_ll": best_m.train_ll,
            "test_exit_top1": ev_te["exit_top1"], "test_exit_brier": ev_te["exit_brier"],
            "pop_exit_top1": pop["pop_exit_top1"], "pop_exit_brier": pop["pop_exit_brier"],
            "mi_exit_bits": mi,
            "success_85": int(pop["pop_exit_top1"] >= 0.85),
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    sum_r_csv = RES_DIR / "exp3_restarts_summary.csv"
    sum_b_csv = RES_DIR / "exp3_budget_summary.csv"
    if args.resume and sum_r_csv.exists() and sum_b_csv.exists():
        print("[SKIP] Exp 3 outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    # Core L=4 diagnostic across N_train in {60, 600} + L in {2, 6, 8} at N_train=600
    tasks_init = []
    for nt in (60, 600):
        for s in range(args.seeds):
            tasks_init.append((s, 4, nt, 200, args.n_test, args.iters))
    for L in (2, 6, 8):
        for s in range(args.seeds):
            tasks_init.append((s, L, 600, 200, args.n_test, args.iters))

    tasks_budget = [(s, 4, nt, args.n_test) for nt in (60, 600) for s in range(args.seeds)]

    all_per_r, all_agg_r, all_curves, all_budget = [], [], {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for pr, ar, cv in pool.map(_run_init_seed, tasks_init):
            all_per_r.extend(pr)
            all_agg_r.extend(ar)
            all_curves.update(cv)
        for br in pool.map(_run_budget_seed, tasks_budget):
            all_budget.extend(br)

    def dump(path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    dump(RES_DIR / "exp3_per_restart_raw.csv", all_per_r)
    dump(RES_DIR / "exp3_restarts_raw.csv", all_agg_r)
    dump(RES_DIR / "exp3_budget_raw.csv", all_budget)
    (RES_DIR / "exp3_ll_curves.json").write_text(json.dumps(all_curves, indent=2) + "\n")

    # Summarize restarts across independent data seeds
    grp = {}
    for r in all_agg_r:
        grp.setdefault((r["L"], r["n_train"], r["init_mode"], r["R"], r["selection"]), []).append(r)
    sum_r = []
    for (L, nt, im, R, sel), items in sorted(grp.items()):
        rec = {"L": L, "n_train": nt, "init_mode": im, "R": R, "selection": sel, "n_seeds": len(items)}
        for m in ("pop_exit_top1", "pop_exit_brier", "test_exit_top1", "test_exit_brier", "train_ll", "mi_exit_bits", "success_85", "total_time_s", "total_iters"):
            st = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
            rec[f"{m}_mean"] = st["mean"]
            rec[f"{m}_sd"] = st["sd"]
            rec[f"{m}_ci_lo"] = st["ci_lo"]
            rec[f"{m}_ci_hi"] = st["ci_hi"]
        sum_r.append(rec)
    dump(sum_r_csv, sum_r)

    # Summarize single-init distribution across ALL (seed, restart) pairs per init_mode at L=4
    single_diag = {}
    for nt in (60, 600):
        for im in INIT_MODES:
            sub = [x for x in all_per_r if x["L"] == 4 and x["n_train"] == nt and x["init_mode"] == im]
            if not sub:
                continue
            lls = np.array([x["train_ll"] for x in sub])
            accs = np.array([x["pop_exit_top1"] for x in sub])
            brs = np.array([x["pop_exit_brier"] for x in sub])
            # Within-seed correlation between train_ll and pop_exit_top1 / pop_exit_brier
            corrs_acc, corrs_br = [], []
            for s in range(args.seeds):
                ss = [x for x in sub if x["data_seed"] == s]
                if len(ss) >= 5:
                    a = np.array([x["train_ll"] for x in ss])
                    b1 = np.array([x["pop_exit_top1"] for x in ss])
                    b2 = np.array([x["pop_exit_brier"] for x in ss])
                    if np.std(a) > 1e-12 and np.std(b1) > 1e-12:
                        corrs_acc.append(float(np.corrcoef(a, b1)[0, 1]))
                    if np.std(a) > 1e-12 and np.std(b2) > 1e-12:
                        corrs_br.append(float(np.corrcoef(a, b2)[0, 1]))
            single_diag[f"L4_N{nt}_{im}"] = {
                "n_runs": len(sub),
                "single_top1_mean": float(np.mean(accs)),
                "single_top1_sd": float(np.std(accs, ddof=1)) if len(accs) > 1 else 0.0,
                "single_brier_mean": float(np.mean(brs)),
                "single_brier_sd": float(np.std(brs, ddof=1)) if len(brs) > 1 else 0.0,
                "single_success_85_rate": float(np.mean(accs >= 0.85)),
                "within_seed_corr_ll_top1_mean": float(np.mean(corrs_acc)) if corrs_acc else float("nan"),
                "within_seed_corr_ll_brier_mean": float(np.mean(corrs_br)) if corrs_br else float("nan"),
            }
    (RES_DIR / "exp3_single_init_diagnostics.json").write_text(json.dumps(single_diag, indent=2) + "\n")

    # Summarize equal-iteration budgets
    grp_b = {}
    for r in all_budget:
        grp_b.setdefault((r["L"], r["n_train"], r["budget"]), []).append(r)
    sum_b = []
    for (L, nt, bud), items in sorted(grp_b.items()):
        rec = {"L": L, "n_train": nt, "budget": bud, "n_seeds": len(items)}
        for m in ("pop_exit_top1", "pop_exit_brier", "train_ll", "mi_exit_bits", "success_85", "wall_time_s", "effective_total_iters"):
            st = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
            rec[f"{m}_mean"] = st["mean"]
            rec[f"{m}_sd"] = st["sd"]
            rec[f"{m}_ci_lo"] = st["ci_lo"]
            rec[f"{m}_ci_hi"] = st["ci_hi"]
        sum_b.append(rec)
    dump(sum_b_csv, sum_b)

    (RES_DIR / "exp3_config.json").write_text(json.dumps({
        "experiment": "exp3_em_symmetry_breaking_and_restarts",
        "seeds": args.seeds, "n_test": args.n_test, "iters": args.iters,
        "init_modes": INIT_MODES, "R_grid": R_GRID, "budgets": BUDGETS,
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2) + "\n")

    print(f"[Exp 3 DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Preview: L=4, N_train=60 & 600, train_ll selection, R=1 vs R=10 vs R=20 ===")
    for nt in (60, 600):
        print(f"--- N_train={nt} ---")
        for im in INIT_MODES:
            r1 = next(x for x in sum_r if x["L"]==4 and x["n_train"]==nt and x["init_mode"]==im and x["R"]==1 and x["selection"]=="train_ll")
            r10 = next(x for x in sum_r if x["L"]==4 and x["n_train"]==nt and x["init_mode"]==im and x["R"]==10 and x["selection"]=="train_ll")
            r20 = next(x for x in sum_r if x["L"]==4 and x["n_train"]==nt and x["init_mode"]==im and x["R"]==20 and x["selection"]=="train_ll")
            print(f"  {im:20s} | R=1: {r1['pop_exit_top1_mean']*100:5.1f}% (BS={r1['pop_exit_brier_mean']:.3f}) | R=10: {r10['pop_exit_top1_mean']*100:5.1f}% (BS={r10['pop_exit_brier_mean']:.3f}) | R=20: {r20['pop_exit_top1_mean']*100:5.1f}% (BS={r20['pop_exit_brier_mean']:.3f})")


if __name__ == "__main__":
    main()
