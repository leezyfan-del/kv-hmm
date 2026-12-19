#!/usr/bin/env python3
"""Audit v2 — Issue 2: Deep Mechanism Audit of Markov-9 Length Extrapolation Failure,
Strong Historical-Compression Baselines (RLE-Markov w/ & w/o count, Skip-gram / Last-Distinct),
and Odd-to-Even Interpolation Spectral / Parity Audit.

Specifically audits:
  1. Why Markov-9 & VOM(max=9) drop to ~25.4% on repeated_tool C_extrapolation
     (Train L in {1..4}, Test L in {5, 6, 8}) even though k=9 >= 8+1:
     Measures full-context coverage, unseen-context rate, effective backoff order,
     fraction of backed-off contexts retaining entry branch Planner_b, total exit mass,
     conditional exit acc/Brier, full next-role acc, exit-vs-continue Brier, NLL per L in {5,6,8}.
  2. Fair strong baselines under identical online conditions:
     A. Sparse Markov-9
     B. VOM(max=9) with suffix backoff
     C. Last-NonShared-Rule
     D. RLE-Markov (both WITHOUT run-length count AND WITH run-length count)
     E. Skip-gram / Last-Distinct-Role Markov
     F. Cloned HMM (c=4, 6, 8)
  3. Mechanistic audit of B_interpolation (Train odd L in {1,3,5,7}, Test even L in {2,4,6}):
     Inspects SharedTool->SharedTool clone transition matrix, eigenvalues (period-2 check),
     step-by-step posterior beliefs, odd vs even exit mass, entry->exit confusion matrix, and MI.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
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
import eval_mixed_corridors as emc


class RLEMarkovModel:
    """Run-Length Encoded Markov model: collapses consecutive identical roles.
    - use_count=False: context = (prev_distinct_role, cur_role) [pure run collapse]
    - use_count=True : context = (prev_distinct_role, cur_role, run_len) with backoff to (prev_distinct_role, cur_role)
    """

    def __init__(self, agents, use_count: bool = False, smoothing: float = 0.05):
        self.agents = list(agents)
        self._ids = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.use_count = use_count
        self.smoothing = smoothing
        self.tbl_cnt = defaultdict(Counter)
        self.tbl_nocnt = defaultdict(Counter)
        self.fallback = defaultdict(Counter)

    @staticmethod
    def _rle_state(history):
        cur = history[-1]
        run_len = 1
        i = len(history) - 2
        while i >= 0 and history[i] == cur:
            run_len += 1
            i -= 1
        prev_distinct = history[i] if i >= 0 else cc.BOS
        return prev_distinct, cur, run_len

    def fit(self, sequences):
        for seq in sequences:
            for i in range(len(seq) - 1):
                prev_d, cur, rlen = self._rle_state(seq[: i + 1])
                nxt = seq[i + 1]
                self.tbl_cnt[(prev_d, cur, rlen)][nxt] += 1
                self.tbl_nocnt[(prev_d, cur)][nxt] += 1
                self.fallback[cur][nxt] += 1
        return self

    def predict_next_vec(self, history):
        prev_d, cur, rlen = self._rle_state(history)
        cnt = None
        if self.use_count:
            cnt = self.tbl_cnt.get((prev_d, cur, rlen))
        if cnt is None:
            cnt = self.tbl_nocnt.get((prev_d, cur)) or self.fallback.get(cur)
        vec = np.full(self.n_agents, self.smoothing / self.n_agents, dtype=np.float64)
        if cnt is not None:
            for a, v in cnt.items():
                idx = self._ids.get(a)
                if idx is not None:
                    vec[idx] += v
        return vec / vec.sum()


class LastDistinctRoleMarkov:
    """Skip-gram / Last-Distinct-Role Markov: keeps (most_recent_role_different_from_current, current_role)."""

    def __init__(self, agents, smoothing: float = 0.05):
        self.agents = list(agents)
        self._ids = {a: i for i, a in enumerate(self.agents)}
        self.n_agents = len(self.agents)
        self.smoothing = smoothing
        self.table = defaultdict(Counter)
        self.fallback = defaultdict(Counter)

    @staticmethod
    def _last_distinct(history):
        cur = history[-1]
        for r in reversed(history[:-1]):
            if r != cur:
                return r
        return cc.BOS

    def fit(self, sequences):
        for seq in sequences:
            for i in range(len(seq) - 1):
                cur, nxt = seq[i], seq[i + 1]
                ld = self._last_distinct(seq[: i + 1])
                self.table[(ld, cur)][nxt] += 1
                self.fallback[cur][nxt] += 1
        return self

    def predict_next_vec(self, history):
        cur = history[-1]
        ld = self._last_distinct(history)
        cnt = self.table.get((ld, cur)) or self.fallback.get(cur)
        vec = np.full(self.n_agents, self.smoothing / self.n_agents, dtype=np.float64)
        if cnt is not None:
            for a, v in cnt.items():
                idx = self._ids.get(a)
                if idx is not None:
                    vec[idx] += v
        return vec / vec.sum()


def diagnose_markov_backoff(mk: cc.SparseMarkovModel, test, te_meta, vocab, domains):
    """Exact per-L backoff & context coverage diagnostics for SparseMarkovModel at corridor exit."""
    ids = {a: i for i, a in enumerate(vocab)}
    analyst_ids = [ids[f"Analyst_{d}"] for d in domains if f"Analyst_{d}" in ids]
    eps = 1e-12
    by_L = defaultdict(lambda: {
        "n": 0, "full_ctx_seen": 0, "eff_orders": [], "retains_branch": 0,
        "exit_mass": [], "cond_ok": 0, "full_ok": 0, "cond_brier": 0.0,
        "exit_vs_cont_brier": 0.0, "nll": 0.0,
    })

    for seq, m in zip(test, te_meta):
        L_val = m["L"]
        hist = seq[: L_val + 1]
        padded = ([cc.BOS] * (mk.order - 1) + list(hist)) if mk.use_bos else list(hist)
        full_m = min(mk.order, len(padded))
        full_ctx = tuple(padded[-full_m:])
        full_seen = int(full_ctx in mk.tables[full_m])

        # Find actual effective backoff order
        eff_m = 0
        matched_ctx = ()
        for order in range(full_m, 0, -1):
            ctx = tuple(padded[-order:])
            if ctx in mk.tables[order]:
                eff_m = order
                matched_ctx = ctx
                break
        retains_branch = int(any(r.startswith("Planner_") for r in matched_ctx))

        probs = mk.predict_next_vec(hist)
        nxt = seq[L_val + 1]
        t_idx = ids.get(nxt, -1)
        exit_mass = float(sum(probs[aid] for aid in analyst_ids))
        a_vec = np.array([float(probs[aid]) for aid in analyst_ids], dtype=np.float64)
        a_vec = (a_vec / a_vec.sum()) if a_vec.sum() > eps else np.full(len(domains), 1.0 / len(domains))

        d = by_L[L_val]
        d["n"] += 1
        d["full_ctx_seen"] += full_seen
        d["eff_orders"].append(eff_m)
        d["retains_branch"] += retains_branch
        d["exit_mass"].append(exit_mass)
        d["cond_ok"] += int(int(np.argmax(a_vec)) == m["exit"])
        d["full_ok"] += int(int(np.argmax(probs)) == t_idx)
        d["cond_brier"] += cc.multiclass_brier(a_vec, m["exit"])
        d["exit_vs_cont_brier"] += (exit_mass - 1.0) ** 2
        d["nll"] += -math.log(max(eps, float(probs[t_idx]) if t_idx >= 0 else 0.0))

    out = []
    for L_val, d in sorted(by_L.items()):
        n = d["n"]
        out.append({
            "L": L_val, "n_test_L": n,
            "full_context_coverage": d["full_ctx_seen"] / n,
            "unseen_context_rate": 1.0 - d["full_ctx_seen"] / n,
            "eff_backoff_order_mean": float(np.mean(d["eff_orders"])),
            "frac_retaining_branch": d["retains_branch"] / n,
            "total_exit_mass_mean": float(np.mean(d["exit_mass"])),
            "cond_exit_acc": d["cond_ok"] / n,
            "full_next_acc": d["full_ok"] / n,
            "exit_vs_cont_brier": d["exit_vs_cont_brier"] / n,
            "cond_exit_brier": d["cond_brier"] / n,
            "exit_nll": d["nll"] / n,
        })
    return out


def _eval_strong_seed(args):
    data_seed, setting_name, n_train, n_test = args
    ds = emc.sample_mixed_dataset(setting_name, "repeated_tool", n_train, n_test, seed=510000 + data_seed * 131 + hash(setting_name) % 9973)
    train, test, te_meta = ds["train"], ds["test"], ds["te_meta"]
    vocab, domains = ds["vocab"], ds["domains"]
    smooth = 0.05 / len(vocab)

    mk9 = cc.SparseMarkovModel(9, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    vom = cc.VariableOrderMarkovModel(9, vocab, min_count=1, smoothing=0.05).fit(train)
    lns = cc.LastNonSharedRoleBaseline(vocab, smoothing=0.05).fit(train)
    rle_nc = RLEMarkovModel(vocab, use_count=False, smoothing=0.05).fit(train)
    rle_wc = RLEMarkovModel(vocab, use_count=True, smoothing=0.05).fit(train)
    ldr = LastDistinctRoleMarkov(vocab, smoothing=0.05).fit(train)

    predictors = {
        "Sparse-Markov-9": lambda seq, m=mk9: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)],
        "VOM(max=9)": lambda seq, m=vom: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)],
        "Last-NonShared-Rule": lambda seq, m=lns: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)],
        "RLE-Markov(no_count)": lambda seq, m=rle_nc: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)],
        "RLE-Markov(with_count)": lambda seq, m=rle_wc: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)],
        "Last-Distinct-Role": lambda seq, m=ldr: [m.predict_next_vec(seq[: i + 1]) for i in range(len(seq) - 1)],
    }

    hmm_models = {}
    for c in (4, 6, 8):
        bm, _ = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=c, iterations=150, restarts=10,
            smoothing=0.05, init_mode="dirichlet_1.0",
            base_init_seed=5100000 + data_seed * 10000 + c * 313 + hash(setting_name) % 997,
        )
        hmm_models[c] = bm
        def _p(seq, m=bm):
            ids = m._ids
            n_a = m.n_agents
            pi, pb = None, None
            out = []
            for i in range(len(seq) - 1):
                ci = ids.get(seq[i])
                if ci is None:
                    pi, pb = None, None
                    out.append(np.full(n_a, 1.0 / n_a))
                else:
                    pb = m.update_block(pi, pb, ci)
                    pi = ci
                    out.append(m.predict_next_from_block(ci, pb))
            return out
        predictors[f"Cloned-HMM(c={c})"] = _p

    # Per-L backoff diagnostics on C_extrapolation for Markov-9
    backoff_rows = []
    if setting_name == "C_extrapolation":
        for r in diagnose_markov_backoff(mk9, test, te_meta, vocab, domains):
            r["data_seed"] = data_seed
            r["model"] = "Sparse-Markov-9"
            backoff_rows.append(r)

    # Evaluate all models overall AND per-L on C_extrapolation
    model_rows = []
    target_Ls = sorted({m["L"] for m in te_meta})
    slices = [("all", None)] + [(f"L={Lv}", {Lv}) for Lv in target_Ls]
    for sl_name, sl_ls in slices:
        if setting_name != "C_extrapolation" and sl_name != "all":
            continue
        for mname, fn in predictors.items():
            met = emc.eval_mixed_metrics(fn, test, te_meta, vocab, domains, long_only_Ls=sl_ls)
            model_rows.append({
                "setting": setting_name, "slice": sl_name, "data_seed": data_seed,
                "model": mname, **met,
            })

    # Mechanistic spectral/parity audit for B_interpolation (seed 0..4, c=4)
    parity_audit = None
    if setting_name == "B_interpolation" and data_seed < 5:
        m4 = hmm_models[4]
        s_idx = m4._ids["SharedTool"]
        a_ids = [m4._ids[f"Analyst_{d}"] for d in domains]
        # Internal 4x4 SharedTool -> SharedTool transition sub-matrix
        T_ss = m4.transition[s_idx*4:(s_idx+1)*4, s_idx*4:(s_idx+1)*4]
        eigvals = np.linalg.eigvals(T_ss)
        eig_sorted = sorted(eigvals, key=lambda z: -abs(z))
        # Step-by-step posterior, exit probability mass, confusion matrix, MI for steps l=1..7
        step_stats = []
        for l_step in range(1, 8):
            shared_seq = ["SharedTool"] * l_step
            mi = cc.compute_corridor_mutual_information(m4, domains, shared_seq)["mi_bits"][-1]
            # Exit mass & conditional confusion matrix (4x4) at step l_step
            conf = np.zeros((4, 4), dtype=np.float64)
            exit_masses = []
            for b, d in enumerate(domains):
                pb = m4.update_block(None, None, m4._ids[f"Planner_{d}"])
                pi = m4._ids[f"Planner_{d}"]
                for _ in range(l_step):
                    pb = m4.update_block(pi, pb, s_idx)
                    pi = s_idx
                nxt = m4.predict_next_from_block(s_idx, pb)
                em = float(sum(nxt[ai] for ai in a_ids))
                exit_masses.append(em)
                av = np.array([nxt[ai] for ai in a_ids])
                conf[b] = (av / av.sum()) if av.sum() > 1e-12 else 0.25
            step_stats.append({
                "step_l": l_step, "parity": "odd" if l_step % 2 == 1 else "even",
                "mean_exit_mass": float(np.mean(exit_masses)),
                "mi_bits": float(mi),
                "diag_prob_mean": float(np.mean(np.diag(conf))),
                "cond_acc_if_exit": float(np.mean([0.9 if int(np.argmax(conf[b])) == b else 0.1/3 for b in range(4)])),
                "confusion_4x4": conf.tolist(),
            })
        parity_audit = {
            "data_seed": data_seed,
            "T_ss_4x4": T_ss.tolist(),
            "T_ss_eigenvalues_real_imag": [[float(z.real), float(z.imag), float(abs(z))] for z in eig_sorted],
            "has_strong_negative_or_complex_period2_eig": any(z.real < -0.25 and abs(z.imag) < 0.25 for z in eig_sorted),
            "step_stats": step_stats,
        }

    return model_rows, backoff_rows, parity_audit


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    cov_csv = V2_RES / "context_coverage.csv"
    bo_csv = V2_RES / "backoff_diagnostics.csv"
    str_csv = V2_RES / "mixed_length_strong_baselines.csv"
    par_json = V2_RES / "odd_even_parity_audit.json"

    if args.resume and bo_csv.exists() and str_csv.exists() and par_json.exists():
        print("[SKIP] extrapolation audit outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    tasks = [(s, st, 600, 1000) for st in ("A_mixed_iid", "B_interpolation", "C_extrapolation", "D_long_tailed") for s in range(args.seeds)]
    all_m, all_b, all_p = [], [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for mr, br, pa in pool.map(_eval_strong_seed, tasks):
            all_m.extend(mr)
            all_b.extend(br)
            if pa is not None:
                all_p.append(pa)

    # Summarize backoff_diagnostics & context_coverage by L in {5,6,8}
    grp_b = {}
    for r in all_b:
        grp_b.setdefault((r["model"], r["L"]), []).append(r)
    bo_sum = []
    for (m, L_val), items in sorted(grp_b.items()):
        rec = {"model": m, "L": L_val, "n_seeds": len(items)}
        for k in ("full_context_coverage", "unseen_context_rate", "eff_backoff_order_mean",
                  "frac_retaining_branch", "total_exit_mass_mean", "cond_exit_acc",
                  "full_next_acc", "exit_vs_cont_brier", "cond_exit_brier", "exit_nll"):
            st = cc.paired_bootstrap_ci([x[k] for x in items], n_boot=3000, seed=2025)
            out_k = k if k.endswith("_mean") else f"{k}_mean"
            sd_k = k[:-5] + "_sd" if k.endswith("_mean") else f"{k}_sd"
            rec[out_k] = st["mean"]
            rec[sd_k] = st["sd"]
        bo_sum.append(rec)

    with bo_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(bo_sum[0].keys()))
        w.writeheader()
        w.writerows(bo_sum)
    # Also write concise context_coverage.csv
    cov_cols = ["model", "L", "n_seeds", "full_context_coverage_mean", "unseen_context_rate_mean", "eff_backoff_order_mean", "frac_retaining_branch_mean", "total_exit_mass_mean"]
    with cov_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cov_cols)
        w.writeheader()
        for r in bo_sum:
            w.writerow({k: r[k] for k in cov_cols})

    # Summarize strong baselines across settings & slices
    grp_m = {}
    for r in all_m:
        grp_m.setdefault((r["setting"], r["slice"], r["model"]), []).append(r)
    m_sum = []
    for (st_n, sl, mn), items in sorted(grp_m.items()):
        rec = {"setting": st_n, "slice": sl, "model": mn, "n_seeds": len(items)}
        for k in ("cond_exit_top1", "cond_exit_brier", "exit_full_top1", "exit_full_brier", "corridor_next_top1", "exit_prob_brier"):
            ci = cc.paired_bootstrap_ci([x[k] for x in items], n_boot=3000, seed=2025)
            rec[f"{k}_mean"] = ci["mean"]
            rec[f"{k}_sd"] = ci["sd"]
            rec[f"{k}_ci_lo"] = ci["ci_lo"]
            rec[f"{k}_ci_hi"] = ci["ci_hi"]
        m_sum.append(rec)
    with str_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(m_sum[0].keys()))
        w.writeheader()
        w.writerows(m_sum)
    par_json.write_text(json.dumps(all_p, indent=2) + "\n")

    print(f"[Extrapolation & Parity Audit DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Markov-9 Backoff Diagnostics on C_extrapolation (repeated_tool, Train L=1..4) ===")
    for r in bo_sum:
        print(f"  L={r['L']}: full_cov={r['full_context_coverage_mean']*100:.1f}% | unseen={r['unseen_context_rate_mean']*100:.1f}% | eff_order={r['eff_backoff_order_mean']:.2f} | retain_branch={r['frac_retaining_branch_mean']*100:.1f}% | exit_mass={r['total_exit_mass_mean']:.4f} | cond_acc={r['cond_exit_acc_mean']*100:.1f}%")
    print("\n=== Strong Baselines on C_extrapolation (all) ===")
    for r in m_sum:
        if r["setting"] == "C_extrapolation" and r["slice"] == "all":
            print(f"  {r['model']:24s}: cond_top1={r['cond_exit_top1_mean']*100:5.1f}% (BS={r['cond_exit_brier_mean']:.3f}) | full_exit_top1={r['exit_full_top1_mean']*100:5.1f}% | exit_prob_BS={r['exit_prob_brier_mean']:.3f}")
    print("\n=== Odd-to-Even Parity Audit (Seed 0, c=4) ===")
    p0 = all_p[0]
    print("  T_ss eigenvalues (re, im, |z|):", [(round(x[0],3), round(x[1],3), round(x[2],3)) for x in p0["T_ss_eigenvalues_real_imag"]])
    for st in p0["step_stats"]:
        print(f"  l={st['step_l']} ({st['parity']:4s}): exit_mass={st['mean_exit_mass']:.4f} | MI={st['mi_bits']:.3f} | diag={st['diag_prob_mean']:.3f} | cond_acc={st['cond_acc_if_exit']*100:5.1f}%")


if __name__ == "__main__":
    main()
