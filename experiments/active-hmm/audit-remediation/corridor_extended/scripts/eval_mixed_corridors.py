#!/usr/bin/env python3
"""Experiment 4: Mixed-Length Corridors & Cross-Length Generalization.

Four settings:
  A: Mixed-length IID        (Train & Test L in {1,2,3,4,6,8})
  B: Interpolation           (Train L in {1,3,5,7}, Test L in {2,4,6})
  C: Extrapolation           (Train L in {1,2,3,4}, Test L in {5,6,8})
  D: Long-tailed length      (Train heavy short-corridor bias; Test evaluated overall & on L in {6,8})

Crucially separates TWO corridor topologies:
  1. `repeated_tool`: B_i -> SharedTool x L -> Y_j -> Summary_j
     (ALL test roles and required transitions appear in training; isolates pure history memory!)
  2. `distinct_tools`: B_i -> SharedTool_1 -> ... -> SharedTool_L -> Y_j -> Summary_j
     (explicitly measures OOV roles in Extrapolation and unseen exit edges in Interpolation!)

Reports (strictly online, never exposing true L or exit indicator to any model):
  - full_next_top1 / full_next_brier (all corridor steps)
  - exit_full_top1 / exit_full_brier (at exit step over full vocab)
  - cond_exit_top1 / cond_exit_brier (at exit step, conditioned on Analyst_0..3 mass)
  - exit_prob_brier (binary Brier for P(exit at next step) across all corridor steps)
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

SCRIPTS_DIR = Path(__file__).resolve().parent
EXT_ROOT = SCRIPTS_DIR.parent
RES_DIR = EXT_ROOT / "results"
sys.path.insert(0, str(SCRIPTS_DIR))
import corridor_core as cc

SETTINGS = {
    "A_mixed_iid": {
        "train_L": [1, 2, 3, 4, 6, 8], "train_w": None,
        "test_L": [1, 2, 3, 4, 6, 8], "test_w": None,
    },
    "B_interpolation": {
        "train_L": [1, 3, 5, 7], "train_w": None,
        "test_L": [2, 4, 6], "test_w": None,
    },
    "C_extrapolation": {
        "train_L": [1, 2, 3, 4], "train_w": None,
        "test_L": [5, 6, 8], "test_w": None,
    },
    "D_long_tailed": {
        "train_L": [1, 2, 3, 4, 6, 8], "train_w": [0.45, 0.25, 0.14, 0.08, 0.05, 0.03],
        "test_L": [1, 2, 3, 4, 6, 8], "test_w": None,  # balanced test + separate rare-long L in {6,8} slice
    },
}


def sample_mixed_dataset(setting_name: str, topology: str, n_train: int, n_test: int, seed: int):
    cfg = SETTINGS[setting_name]
    rng = np.random.default_rng(seed)
    domains = cc.branch_names(4)

    def draw_split(n, L_choices, weights):
        p = None if weights is None else (np.array(weights, dtype=np.float64) / sum(weights))
        Ls = rng.choice(L_choices, size=n, p=p)
        ev = cc.sample_paired_branch_events(n, 0, n_branches=4, correct_prob=0.9, seed=int(rng.integers(0, 10**9)))["train"]
        seqs, meta = [], []
        for L_val, (b, y) in zip(Ls.tolist(), ev):
            shared = (["SharedTool"] * L_val) if topology == "repeated_tool" else [f"SharedTool_{i+1}" for i in range(L_val)]
            seqs.append([f"Planner_{domains[b]}"] + shared + [f"Analyst_{domains[y]}", f"Summary_{domains[y]}"])
            meta.append({"L": L_val, "entry": b, "exit": y})
        return seqs, meta

    train, tr_meta = draw_split(n_train, cfg["train_L"], cfg["train_w"])
    test, te_meta = draw_split(n_test, cfg["test_L"], cfg["test_w"])
    train_vocab = sorted({a for s in train for a in s})
    train_edges = {(s[i], s[i + 1]) for s in train for i in range(len(s) - 1)}

    # Support coverage audit (strictly diagnostic, never fed to models)
    te_roles = [a for s in test for a in s]
    oov_role_rate = sum(1 for a in te_roles if a not in train_vocab) / len(te_roles)
    exit_edges_seen = sum(1 for s, m in zip(test, te_meta) if (s[m["L"]], s[m["L"] + 1]) in train_edges) / len(test)
    return {
        "train": train, "test": test, "tr_meta": tr_meta, "te_meta": te_meta,
        "vocab": train_vocab, "domains": domains,
        "oov_role_rate": oov_role_rate, "exit_edge_seen_rate": exit_edges_seen,
    }


def eval_mixed_metrics(predict_seq_fn, test, te_meta, vocab, domains, long_only_Ls=None):
    ids = {a: i for i, a in enumerate(vocab)}
    analyst_ids = [ids.get(f"Analyst_{d}", -1) for d in domains]
    analyst_set = set(i for i in analyst_ids if i >= 0)

    cor_tot = cor_ok = 0
    cor_brier = 0.0
    exit_tot = exit_full_ok = cond_exit_ok = 0
    exit_full_brier = cond_exit_brier = exit_prob_brier = 0.0
    cor_exit_prob_tot = 0

    for seq, m in zip(test, te_meta):
        if long_only_Ls is not None and m["L"] not in long_only_Ls:
            continue
        L_val = m["L"]
        step_probs = predict_seq_fn(seq)  # list of len(seq)-1 prob vectors over vocab
        # Corridor positions are i = 1 .. L_val (the shared tool positions)
        for i in range(1, L_val + 1):
            p = step_probs[i]
            nxt = seq[i + 1]
            t_idx = ids.get(nxt, -1)
            pred_idx = int(np.argmax(p))
            is_ok = int(t_idx >= 0 and pred_idx == t_idx)
            br = cc.multiclass_brier(p, t_idx)

            cor_tot += 1
            cor_ok += is_ok
            cor_brier += br

            # Binary exit probability: P(next is any Analyst_j)
            p_exit = float(sum(p[aid] for aid in analyst_set))
            y_exit = 1.0 if (i == L_val) else 0.0
            exit_prob_brier += (p_exit - y_exit) ** 2
            cor_exit_prob_tot += 1

            if i == L_val:
                exit_tot += 1
                exit_full_ok += is_ok
                exit_full_brier += br
                # Conditional exit distribution over the 4 Analyst roles
                a_vec = np.array([float(p[aid]) if aid >= 0 else 0.0 for aid in analyst_ids], dtype=np.float64)
                s_a = float(a_vec.sum())
                if s_a > 1e-12:
                    a_vec /= s_a
                else:
                    a_vec[:] = 1.0 / len(domains)
                y_b = m["exit"]
                cond_exit_ok += int(int(np.argmax(a_vec)) == y_b)
                cond_exit_brier += cc.multiclass_brier(a_vec, y_b)

    return {
        "corridor_next_top1": cor_ok / max(1, cor_tot),
        "corridor_next_brier": cor_brier / max(1, cor_tot),
        "exit_full_top1": exit_full_ok / max(1, exit_tot),
        "exit_full_brier": exit_full_brier / max(1, exit_tot),
        "cond_exit_top1": cond_exit_ok / max(1, exit_tot),
        "cond_exit_brier": cond_exit_brier / max(1, exit_tot),
        "exit_prob_brier": exit_prob_brier / max(1, cor_exit_prob_tot),
    }


def _eval_one_seed(args):
    data_seed, setting_name, topology, n_train, n_test, restarts, iters = args
    ds = sample_mixed_dataset(setting_name, topology, n_train, n_test, seed=60000 + data_seed * 131 + hash((setting_name, topology)) % 9973)
    train, test, te_meta = ds["train"], ds["test"], ds["te_meta"]
    vocab, domains = ds["vocab"], ds["domains"]
    smooth = 0.05 / len(vocab)

    models = {}
    for k in (1, 2, 3, 5, 9):
        mk = cc.SparseMarkovModel(k, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
        models[f"Markov-{k}"] = lambda seq, m=mk: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)]

    vom = cc.VariableOrderMarkovModel(max_order=9, agents=vocab, min_count=1, smoothing=0.05).fit(train)
    models["VOM(max=9)"] = lambda seq, m=vom: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)]

    lns = cc.LastNonSharedRoleBaseline(vocab, smoothing=0.05).fit(train)
    models["Last-NonShared-Rule"] = lambda seq, m=lns: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)]

    # Cloned HMM (c=4 and c=8 for repeated_tool where clones can encode both branch and corridor step)
    c_list = [4, 8] if topology == "repeated_tool" else [4]
    for c in c_list:
        best_m, _ = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=c, iterations=iters, restarts=restarts,
            smoothing=0.05, init_mode="dirichlet_1.0",
            base_init_seed=2300000 + data_seed * 10000 + c * 313 + (0 if topology == "repeated_tool" else 5000),
        )
        def _pred_hmm(seq, m=best_m):
            ids = m._ids
            n_a = m.n_agents
            prev_idx, post_b = None, None
            out = []
            for i in range(len(seq) - 1):
                ci = ids.get(seq[i])
                if ci is None:
                    prev_idx, post_b = None, None
                    out.append(np.full(n_a, 1.0 / n_a))
                else:
                    post_b = m.update_block(prev_idx, post_b, ci)
                    prev_idx = ci
                    out.append(m.predict_next_from_block(ci, post_b))
            return out
        models[f"Cloned-HMM(c={c})"] = _pred_hmm

    rows = []
    slices = [("all", None)]
    if setting_name == "D_long_tailed":
        slices.append(("rare_long_L6_8", {6, 8}))
    for sl_name, sl_ls in slices:
        for mname, fn in models.items():
            met = eval_mixed_metrics(fn, test, te_meta, vocab, domains, long_only_Ls=sl_ls)
            rows.append({
                "setting": setting_name, "topology": topology, "slice": sl_name,
                "data_seed": data_seed, "model": mname,
                "oov_role_rate": ds["oov_role_rate"],
                "exit_edge_seen_rate": ds["exit_edge_seen_rate"],
                **met,
            })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--n-train", type=int, default=600)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--restarts", type=int, default=10)
    p.add_argument("--iters", type=int, default=150)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    sum_csv = RES_DIR / "exp4_mixed_summary.csv"
    if args.resume and sum_csv.exists():
        print("[SKIP] Exp 4 outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    tasks = []
    for setting_name in SETTINGS:
        for topology in ("repeated_tool", "distinct_tools"):
            for s in range(args.seeds):
                tasks.append((s, setting_name, topology, args.n_train, args.n_test, args.restarts, args.iters))

    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_eval_one_seed, tasks):
            all_rows.extend(res)

    with (RES_DIR / "exp4_mixed_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    grp = {}
    for r in all_rows:
        grp.setdefault((r["setting"], r["topology"], r["slice"], r["model"]), []).append(r)

    sum_rows = []
    for (st_name, topo, sl, mname), items in sorted(grp.items()):
        rec = {
            "setting": st_name, "topology": topo, "slice": sl, "model": mname,
            "n_seeds": len(items),
            "oov_role_rate": float(np.mean([x["oov_role_rate"] for x in items])),
            "exit_edge_seen_rate": float(np.mean([x["exit_edge_seen_rate"] for x in items])),
        }
        for m in ("corridor_next_top1", "corridor_next_brier", "exit_full_top1", "exit_full_brier", "cond_exit_top1", "cond_exit_brier", "exit_prob_brier"):
            ci = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
            rec[f"{m}_mean"] = ci["mean"]
            rec[f"{m}_sd"] = ci["sd"]
            rec[f"{m}_ci_lo"] = ci["ci_lo"]
            rec[f"{m}_ci_hi"] = ci["ci_hi"]
        sum_rows.append(rec)

    with sum_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    (RES_DIR / "exp4_config.json").write_text(json.dumps({
        "experiment": "exp4_mixed_length_generalization",
        "seeds": args.seeds, "n_train": args.n_train, "n_test": args.n_test,
        "restarts": args.restarts, "iters": args.iters, "elapsed_s": time.perf_counter() - t0,
    }, indent=2) + "\n")

    print(f"[Exp 4 DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Preview: repeated_tool (zero OOV) Conditional Exit Top-1 ===")
    for st_name in SETTINGS:
        print(f"--- {st_name} ---")
        for r in sum_rows:
            if r["setting"] == st_name and r["topology"] == "repeated_tool" and r["slice"] == "all":
                print(f"  {r['model']:20s}: cond_exit_top1={r['cond_exit_top1_mean']*100:5.1f}% (BS={r['cond_exit_brier_mean']:.3f}) | exit_prob_BS={r['exit_prob_brier_mean']:.3f}")


if __name__ == "__main__":
    main()
