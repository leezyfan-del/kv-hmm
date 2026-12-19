#!/usr/bin/env python3
"""Experiment 1: High-order Markov baselines, fixed-window memory limit, and Cloned HMM.

Runs both:
  - Protocol A (original 5% neighbor-noise protocol, 30 seeds, N_train=60, N_test=1000 + pop)
  - Protocol B (strictly paired 4-branch symmetric 0.9/0.0333 protocol, 30 paired data seeds,
    N_train in {60, 120, 300, 600, 1200}, N_test=1000 + exact population metrics)

Models evaluated on L in {1, 2, 3, 4, 6, 8}:
  - Sparse Markov-1 .. Markov-9 (BOS + backoff + smoothing=0.05/|A|)
  - Oracle-order Markov (k = L + 1)
  - Variable-Order Markov (VOM, max_order=9)
  - Last Non-Shared Role baseline (auto-detected shared roles from train)
  - Cloned HMM (c=4): both single-init mean and R=10 restarts (selected by train LL)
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

L_LIST = [1, 2, 3, 4, 6, 8]
N_TRAIN_LIST = [60, 120, 300, 600, 1200]
MARKOV_ORDERS = list(range(1, 10))


def _eval_one_seed_protocol_b(args):
    data_seed, n_train, n_test, restarts, iters = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    events = cc.sample_paired_branch_events(n_train, n_test, n_branches=4, correct_prob=0.9, seed=10000 + data_seed)
    rows = []

    for L in L_LIST:
        ds = cc.materialize_protocol_b(events, corridor_len=L, n_branches=4)
        train, test = ds["train"], ds["test"]
        vocab, domains = ds["train_vocab"], ds["domains"]
        shared = [f"SharedTool_{i+1}" for i in range(L)]
        ep_fn = lambda seq, ep=L: ep
        smooth = 0.05 / len(vocab)

        # 1. Markov-1..9
        mk_models = {}
        for k in MARKOV_ORDERS:
            mk = cc.SparseMarkovModel(k, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
            mk_models[k] = mk
            ev = cc.eval_predictor_on_trajectories(mk.predict_next_vec, test, vocab, exit_pos_fn=ep_fn)
            pred_mat = np.array([mk.predict_next_vec([f"Planner_{d}"] + shared) for d in domains])
            pop = cc.eval_exact_population_exit(pred_mat, vocab, domains, Q_true)
            rows.append({
                "protocol": "B", "data_seed": data_seed, "n_train": n_train, "L": L,
                "model": f"Markov-{k}", "restarts": 1,
                **ev, **pop,
            })

        # 2. Oracle-order Markov (k = L + 1)
        k_oracle = L + 1
        mk_o = mk_models[k_oracle]
        ev_o = cc.eval_predictor_on_trajectories(mk_o.predict_next_vec, test, vocab, exit_pos_fn=ep_fn)
        pred_o = np.array([mk_o.predict_next_vec([f"Planner_{d}"] + shared) for d in domains])
        pop_o = cc.eval_exact_population_exit(pred_o, vocab, domains, Q_true)
        rows.append({
            "protocol": "B", "data_seed": data_seed, "n_train": n_train, "L": L,
            "model": "Oracle-Markov(L+1)", "restarts": 1,
            **ev_o, **pop_o,
        })

        # 3. Variable-Order Markov (VOM)
        vom = cc.VariableOrderMarkovModel(max_order=9, agents=vocab, min_count=1, smoothing=0.05).fit(train)
        ev_v = cc.eval_predictor_on_trajectories(vom.predict_next_vec, test, vocab, exit_pos_fn=ep_fn)
        pred_v = np.array([vom.predict_next_vec([f"Planner_{d}"] + shared) for d in domains])
        pop_v = cc.eval_exact_population_exit(pred_v, vocab, domains, Q_true)
        rows.append({
            "protocol": "B", "data_seed": data_seed, "n_train": n_train, "L": L,
            "model": "VOM(max=9)", "restarts": 1,
            **ev_v, **pop_v,
        })

        # 4. Last Non-Shared Role rule baseline
        lns = cc.LastNonSharedRoleBaseline(vocab, smoothing=0.05).fit(train)
        ev_l = cc.eval_predictor_on_trajectories(lns.predict_next_vec, test, vocab, exit_pos_fn=ep_fn)
        pred_l = np.array([lns.predict_next_vec([f"Planner_{d}"] + shared) for d in domains])
        pop_l = cc.eval_exact_population_exit(pred_l, vocab, domains, Q_true)
        rows.append({
            "protocol": "B", "data_seed": data_seed, "n_train": n_train, "L": L,
            "model": "Last-NonShared-Rule", "restarts": 1,
            **ev_l, **pop_l,
        })

        # 5. Cloned HMM (c=4): R=10 restarts (dirichlet_1.0) -> record both R=1 (first init) and R=10 (best train LL)
        init_base = 500000 + data_seed * 10000 + L * 100 + n_train
        best_m, all_ms = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=4, iterations=iters, restarts=restarts,
            smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=init_base,
        )
        # Single-init (r=0)
        m0 = all_ms[0]
        ev0 = cc.eval_cloned_hmm_fast(m0, test, exit_pos_fn=ep_fn)
        pop0 = cc.eval_exact_population_exit(m0.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
        rows.append({
            "protocol": "B", "data_seed": data_seed, "n_train": n_train, "L": L,
            "model": "Cloned-HMM(c=4,R=1)", "restarts": 1,
            **ev0, **pop0,
        })
        # Multi-restart (best train LL)
        evb = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
        popb = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
        rows.append({
            "protocol": "B", "data_seed": data_seed, "n_train": n_train, "L": L,
            "model": f"Cloned-HMM(c=4,R={restarts})", "restarts": restarts,
            **evb, **popb,
        })
    return rows


def _eval_one_seed_protocol_a(args):
    data_seed, restarts, iters = args
    rows = []
    # Protocol A true Q: 0.95 diagonal, 0.05 on (b+1)%4
    Q_a = np.zeros((4, 4), dtype=np.float64)
    for b in range(4):
        Q_a[b, b] = 0.95
        Q_a[b, (b + 1) % 4] = 0.05

    for L in [1, 2, 3, 4]:
        ds = cc.generate_protocol_a(L, n_branches=4, n_train=60, n_test=1000, noise=0.05, seed=2025 + data_seed * 97, paired_seed=True)
        train, test = ds["train"], ds["test"]
        vocab, domains = ds["train_vocab"], ds["domains"]
        shared = [f"SharedTool_{i+1}" for i in range(L)]
        ep_fn = lambda seq, ep=L: ep
        for k in (1, 2, 3, 4, 5):
            mk = cc.SparseMarkovModel(k, vocab, smoothing=0.0, use_bos=False, backoff=True).fit(train)
            ev = cc.eval_predictor_on_trajectories(mk.predict_next_vec, test, vocab, exit_pos_fn=ep_fn)
            pred_mat = np.array([mk.predict_next_vec([f"Planner_{d}"] + shared) for d in domains])
            pop = cc.eval_exact_population_exit(pred_mat, vocab, domains, Q_a)
            rows.append({
                "protocol": "A", "data_seed": data_seed, "n_train": 60, "L": L,
                "model": f"Markov-{k}", "restarts": 1, **ev, **pop,
            })
        best_m, all_ms = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=4, iterations=iters, restarts=restarts,
            smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=900000 + data_seed * 1000 + L * 50,
        )
        evb = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
        popb = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared), vocab, domains, Q_a)
        rows.append({
            "protocol": "A", "data_seed": data_seed, "n_train": 60, "L": L,
            "model": f"Cloned-HMM(c=4,R={restarts})", "restarts": restarts, **evb, **popb,
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--restarts", type=int, default=10)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    raw_csv = RES_DIR / "exp1_raw.csv"
    sum_csv = RES_DIR / "exp1_summary.csv"
    cfg_json = RES_DIR / "exp1_config.json"

    if args.resume and sum_csv.exists() and raw_csv.exists():
        print(f"[SKIP] {sum_csv} already exists (--resume).")
        return

    t0 = time.perf_counter()
    tasks_b = [(s, nt, args.n_test, args.restarts, args.iters) for nt in N_TRAIN_LIST for s in range(args.seeds)]
    tasks_a = [(s, args.restarts, args.iters) for s in range(args.seeds)]
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_eval_one_seed_protocol_b, tasks_b):
            all_rows.extend(res)
        for res in pool.map(_eval_one_seed_protocol_a, tasks_a):
            all_rows.extend(res)

    fieldnames = list(all_rows[0].keys())
    with raw_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(all_rows)

    # Aggregate with paired bootstrap 95% CI across independent data seeds
    grouped = {}
    for r in all_rows:
        key = (r["protocol"], r["n_train"], r["L"], r["model"])
        grouped.setdefault(key, []).append(r)

    summary_rows = []
    for (proto, nt, L, model), items in sorted(grouped.items()):
        items = sorted(items, key=lambda x: x["data_seed"])
        row = {"protocol": proto, "n_train": nt, "L": L, "model": model, "n_seeds": len(items)}
        for metric in ("exit_top1", "exit_brier", "exit_nll", "pop_exit_top1", "pop_exit_brier", "pop_exit_nll"):
            st = cc.paired_bootstrap_ci([x[metric] for x in items], n_boot=3000, seed=2025)
            row[f"{metric}_mean"] = st["mean"]
            row[f"{metric}_sd"] = st["sd"]
            row[f"{metric}_ci_lo"] = st["ci_lo"]
            row[f"{metric}_ci_hi"] = st["ci_hi"]
        summary_rows.append(row)

    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    cfg_json.write_text(json.dumps({
        "experiment": "exp1_high_order_markov_and_memory_limit",
        "seeds": args.seeds, "n_test": args.n_test, "restarts": args.restarts,
        "iters": args.iters, "L_list": L_LIST, "n_train_list": N_TRAIN_LIST,
        "elapsed_s": time.perf_counter() - t0,
    }, indent=2) + "\n")

    print(f"[Exp 1 DONE in {time.perf_counter() - t0:.1f}s] rows={len(all_rows)}, summary={len(summary_rows)}")
    # Print compact Protocol B N_train=600 preview
    print("\n=== Preview: Protocol B, N_train=600, Exact Population Exit Top-1 (30 seeds) ===")
    models_show = ["Markov-1", "Markov-2", "Markov-3", "Markov-4", "Markov-5", "Markov-7", "Markov-9", "Oracle-Markov(L+1)", "VOM(max=9)", "Last-NonShared-Rule", "Cloned-HMM(c=4,R=1)", f"Cloned-HMM(c=4,R={args.restarts})"]
    lookup = {(r["L"], r["model"]): r for r in summary_rows if r["protocol"] == "B" and r["n_train"] == 600}
    hdr = f"{'Model':22s} | " + " | ".join(f"L={L:d}     " for L in L_LIST)
    print(hdr)
    print("-" * len(hdr))
    for m in models_show:
        vals = [f"{lookup[(L, m)]['pop_exit_top1_mean']*100:6.2f}%" for L in L_LIST]
        print(f"{m:22s} | " + " | ".join(vals))


if __name__ == "__main__":
    main()
