#!/usr/bin/env python3
"""Audit v2 — Issue 3: First-Hitting Time Indexing Audit, Human-Verifiable Trace,
Analytical vs Brute-Force vs Model Recursion Cross-Check, and Three Target Metrics.

Explicitly audits the time-index question at L=4, H=4:
  Trajectory: pos 0 = Planner_b (B_i), pos 1 = S1, pos 2 = S2, pos 3 = S3, pos 4 = S4, pos 5 = Analyst_y (Y_j), pos 6 = Summary_y
  - After observing B_i (pos=0): true distance to Y_j is L+1 = 5 (OUTSIDE H=4!).
  - After observing S1  (pos=1): true distance to Y_j is L   = 4 (INSIDE  H=4!).
  - Round 1 `eval_first_hitting.py` defined `entry` as pos=1 (post-S1), NOT pos=0 (post-B_i)!

Evaluates BOTH `post_entry_Bi (pos=0)`, `post_S1 (pos=1)`, `midpoint (pos=L//2)`, and `pre_exit (pos=L)`
across H in {1, 2, 3, 4, 5, 6, 8, 16}, reporting:
  - Metric A: All-role first-hitting CDF Brier (over all |A| roles)
  - Metric B: Branch-specific exit first-hitting CDF Brier (over Analyst_0..3 ONLY)
  - Metric C: Cacheable reusable prefix first-hitting CDF Brier (over SharedTool_1..L + Analyst_0..3 + Summary_0..3)
Plus exact complexity scaling benchmark verifying O(H S^2 |A|) dense all-target recursion.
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

V2_SCRIPTS = Path(__file__).resolve().parent
V2_ROOT = V2_SCRIPTS.parent
V2_RES = V2_ROOT / "results"
EXT_ROOT = V2_ROOT.parent
sys.path.insert(0, str(EXT_ROOT / "scripts"))
import corridor_core as cc

H_GRID = [1, 2, 3, 4, 5, 6, 8, 16]


def exact_markov_reachable_first_hitting(mk: cc.SparseMarkovModel, history: list[str], target_roles: list[str], max_H: int) -> np.ndarray:
    """Exact reachable-state first-hitting DP on the UNSMOOTHED observed transition graph
    (zero exponential smoothing blowup, exact probabilities for observed transitions).
    """
    k = mk.order
    init_ctx = tuple(([cc.BOS] * (k - 1) + list(history))[-k:]) if mk.use_bos else tuple(history[-k:])
    next_cache = {}
    def get_next(ctx):
        if ctx not in next_cache:
            # Find highest matched order in mk.tables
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

    cdf = np.zeros((max_H, len(target_roles)), dtype=np.float64)
    for j, target in enumerate(target_roles):
        dist = {init_ctx: 1.0}
        cum = 0.0
        for h in range(max_H):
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


def analytical_true_cdf(L: int, pos: int, entry_b: int, vocab: list[str], domains: list[str], Q_true: np.ndarray, max_H: int, observed_exit_y: int | None = None) -> np.ndarray:
    """Exact analytical population CDF P(Delta_a <= h | B=entry_b, O_0..pos) under Protocol B
    for trajectory [Planner_b, SharedTool_1..L, Analyst_y, Summary_y] (terminates at pos=L+2).
    If pos == L+1, Analyst_y has ALREADY been observed, so Summary_y follows deterministically (prob 1.0).
    """
    cdf = np.zeros((max_H, len(vocab)), dtype=np.float64)
    v_idx = {a: i for i, a in enumerate(vocab)}
    # Deterministic remaining shared tools: SharedTool_{m} is at trajectory index m (1..L)
    for m in range(pos + 1, L + 1):
        d = m - pos  # >= 1
        if d <= max_H:
            cdf[d - 1 :, v_idx[f"SharedTool_{m}"]] = 1.0
    # Branch-specific exits: Analyst_j at index L+1, Summary_j at index L+2
    d_A = (L + 1) - pos
    d_S = (L + 2) - pos
    if pos == L + 1 and observed_exit_y is not None:
        if 1 <= d_S <= max_H:
            cdf[d_S - 1 :, v_idx[f"Summary_{domains[observed_exit_y]}"]] = 1.0
    else:
        for j, dom in enumerate(domains):
            q = float(Q_true[entry_b, j])
            if 1 <= d_A <= max_H:
                cdf[d_A - 1 :, v_idx[f"Analyst_{dom}"]] = q
            if 1 <= d_S <= max_H:
                cdf[d_S - 1 :, v_idx[f"Summary_{dom}"]] = q
    return cdf


def generate_human_verifiable_trace():
    """Print & save a complete human-verifiable trajectory trace at L=4 (B=Macro -> Y=Macro)
    showing exact pos t, observed prefix, O_t, true Delta_a, analytical CDF, explicit Cloned HMM CDF,
    and learned Cloned HMM CDF across every target role and H=1..6.
    """
    L = 4
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    domains = cc.branch_names(4)
    ev = cc.sample_paired_branch_events(600, 100, 4, 0.9, seed=100400)
    ds = cc.materialize_protocol_b(ev, L, 4)
    vocab = ds["train_vocab"]
    seq = ["Planner_Macro", "SharedTool_1", "SharedTool_2", "SharedTool_3", "SharedTool_4", "Analyst_Macro", "Summary_Macro"]

    exp_m = cc.construct_explicit_optimal_cloned_hmm(L, 4, 4, 0.9)
    # Reorder exp_m vocab to match vocab if needed (both sorted)
    assert exp_m.agents == vocab
    learned_m, _ = cc.fit_cloned_hmm_restarts(
        ds["train"], vocab, clones=6, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=55555,
    )
    fh_exp = exp_m.first_hit_tables(8)
    fh_lrn = learned_m.first_hit_tables(8)

    trace_rows = []
    # Walk t = 0..5 (0=Planner_Macro, 1=S1, 2=S2, 3=S3, 4=S4, 5=Analyst_Macro)
    pb_e, pi_e = None, None
    pb_l, pi_l = None, None
    key_targets = ["SharedTool_1", "SharedTool_2", "SharedTool_4", "Analyst_Macro", "Analyst_Valuation", "Summary_Macro"]

    for t in range(len(seq) - 1):
        role = seq[t]
        ci = vocab.index(role)
        pb_e = exp_m.update_block(pi_e, pb_e, ci)
        pi_e = ci
        pb_l = learned_m.update_block(pi_l, pb_l, ci)
        pi_l = ci

        cdf_true = analytical_true_cdf(L, t, 0, vocab, domains, Q_true, 8, observed_exit_y=(0 if t == L + 1 else None))
        cdf_exp = np.einsum("c,hca->ha", pb_e, fh_exp[:, ci*4:(ci+1)*4, :])
        cdf_lrn = np.einsum("c,hca->ha", pb_l, fh_lrn[:, ci*6:(ci+1)*6, :])

        # Verify explicit construction matches analytical truth to < 1e-9!
        max_ana_err = float(np.max(np.abs(cdf_exp - cdf_true)))
        assert max_ana_err < 1e-8, f"Explicit HMM vs analytical mismatch at t={t}: {max_ana_err}"

        for target in key_targets:
            ti = vocab.index(target)
            # True first future occurrence strictly after t (h >= 1)
            fut = [idx - t for idx in range(t + 1, len(seq)) if seq[idx] == target]
            true_delta = fut[0] if fut else -1  # -1 denotes infinity (never visited in remainder of episode)
            for h in (1, 2, 3, 4, 5, 6):
                y_ind = 1.0 if (true_delta > 0 and true_delta <= h) else 0.0
                trace_rows.append({
                    "t": t,
                    "pos_label": {0: "post_Bi", 1: "post_S1", 2: "midpoint_S2", 3: "S3", 4: "pre_exit_S4", 5: "post_Analyst"}[t],
                    "observed_prefix": " -> ".join(seq[: t + 1]),
                    "current_role_Ot": role,
                    "target_role": target,
                    "true_first_future_pos": (t + true_delta) if true_delta > 0 else "INF",
                    "true_delta": true_delta if true_delta > 0 else "INF",
                    "h": h,
                    "true_indicator_I(Delta<=h)": int(y_ind),
                    "analytical_pop_CDF": f"{cdf_true[h-1, ti]:.6f}",
                    "explicit_HMM_CDF": f"{cdf_exp[h-1, ti]:.6f}",
                    "learned_HMM_c6_CDF": f"{cdf_lrn[h-1, ti]:.6f}",
                    "learned_brier_this_target_h": f"{(cdf_lrn[h-1, ti] - y_ind)**2:.6f}",
                })
    return trace_rows


def _eval_fh_seed(args):
    data_seed, L, n_train, n_test = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    ev = cc.sample_paired_branch_events(n_train, n_test, 4, 0.9, seed=181000 + data_seed)
    ds = cc.materialize_protocol_b(ev, L, 4)
    train, test = ds["train"], ds["test"]
    vocab, domains = ds["train_vocab"], ds["domains"]
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    max_H = max(H_GRID)

    # Role subsets for Metrics A, B, C
    all_idx = list(range(len(vocab)))
    exit_idx = [vocab.index(f"Analyst_{d}") for d in domains]
    cacheable_idx = [vocab.index(r) for r in shared] + exit_idx + [vocab.index(f"Summary_{d}") for d in domains]
    target_groups = {
        "MetricA_AllRoles": all_idx,
        "MetricB_BranchExitsOnly": exit_idx,
        "MetricC_CacheablePrefixes": cacheable_idx,
    }

    # Fit models
    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=0.0, use_bos=True, backoff=True).fit(train)
    mk2 = cc.SparseMarkovModel(2, vocab, smoothing=0.0, use_bos=True, backoff=True).fit(train)
    mko = cc.SparseMarkovModel(L + 1, vocab, smoothing=0.0, use_bos=True, backoff=True).fit(train)
    hmm4, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=4, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=1810000 + data_seed * 1000 + L * 50,
    )
    hmm6, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=6, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=1910000 + data_seed * 1000 + L * 50,
    )
    fh4 = hmm4.first_hit_tables(max_H)
    fh6 = hmm6.first_hit_tables(max_H)

    positions = [
        ("post_Bi(t=0)", 0),
        ("post_S1(t=1)", 1),
        ("midpoint", max(1, L // 2)),
        ("pre_exit(t=L)", L),
    ]

    # Precompute CDF matrices (max_H, |vocab|) per (model, pos_label, entry_b)
    cdfs = {}
    for pos_label, pos in positions:
        for b, dom in enumerate(domains):
            hist = [f"Planner_{dom}"] + shared[:pos]
            cdfs[("Analytical-Oracle", pos_label, b)] = analytical_true_cdf(L, pos, b, vocab, domains, Q_true, max_H)
            cdfs[("Markov-1", pos_label, b)] = exact_markov_reachable_first_hitting(mk1, hist, vocab, max_H)
            cdfs[("Markov-2", pos_label, b)] = exact_markov_reachable_first_hitting(mk2, hist, vocab, max_H)
            cdfs[("Oracle-Markov(L+1)", pos_label, b)] = exact_markov_reachable_first_hitting(mko, hist, vocab, max_H)
            for mname, hmm, fh in [("Cloned-HMM(c=4)", hmm4, fh4), ("Cloned-HMM(c=6)", hmm6, fh6)]:
                pb, pi = None, None
                for role in hist:
                    ci = hmm._ids[role]
                    pb = hmm.update_block(pi, pb, ci)
                    pi = ci
                c = hmm.clones
                cdfs[(mname, pos_label, b)] = np.einsum("c,hca->ha", pb, fh[:, pi*c:(pi+1)*c, :])

    # Exact population CDF Brier for each (model, pos_label, target_group, H)
    # Note: for a deterministic future hit at d_r <= H, E[(p - 1)^2] = (p-1)^2;
    # for a branch exit Analyst_j (prob Q[b,j] at d_A), E[(p - I[hit])^2] = Q[b,j]*(p-1)^2 + (1-Q[b,j])*p^2
    # = (p - Q_hit)^2 + Q_hit*(1 - Q_hit) where Q_hit = analytical_true_cdf[H-1, j]!
    # That holds identically for EVERY target role (deterministic or stochastic)!
    rows_h = []
    rows_t = []
    for pos_label, pos in positions:
        for mname in ("Analytical-Oracle", "Markov-1", "Markov-2", "Oracle-Markov(L+1)", "Cloned-HMM(c=4)", "Cloned-HMM(c=6)"):
            for H in H_GRID:
                # Compute per-role exact population Brier averaged over 4 uniform entry branches
                role_briers = np.zeros(len(vocab), dtype=np.float64)
                for b in range(4):
                    q_hit = cdfs[("Analytical-Oracle", pos_label, b)][H - 1]  # (|vocab|,)
                    p_hat = cdfs[(mname, pos_label, b)][H - 1]
                    role_briers += 0.25 * (q_hit * (p_hat - 1.0)**2 + (1.0 - q_hit) * (p_hat**2))
                for gname, idxs in target_groups.items():
                    rows_h.append({
                        "data_seed": data_seed, "L": L, "pos_label": pos_label, "pos": pos,
                        "model": mname, "H": H, "metric_group": gname,
                        "cdf_brier": float(np.mean(role_briers[idxs])),
                    })
                if data_seed == 0 and L == 4 and H in (4, 5, 8) and mname in ("Analytical-Oracle", "Markov-1", "Cloned-HMM(c=4)", "Cloned-HMM(c=6)"):
                    for ri, rname in enumerate(vocab):
                        cat = "shared" if rname.startswith("SharedTool_") else ("exit_analyst" if rname.startswith("Analyst_") else ("summary" if rname.startswith("Summary_") else "entry_planner"))
                        rows_t.append({
                            "L": L, "pos_label": pos_label, "model": mname, "H": H,
                            "target_role": rname, "category": cat, "pop_cdf_brier": float(role_briers[ri]),
                        })
    return rows_h, rows_t


def benchmark_fh_complexity():
    """Verify exact O(H S^2 |A|) dense all-target first-hitting recursion scaling."""
    out = []
    for n_a in (16, 32, 64, 128):
        c = 4
        S = n_a * c
        rng = np.random.default_rng(7)
        init = rng.dirichlet(np.ones(S))
        trans = rng.dirichlet(np.ones(S), size=S)
        m = cc.ClonedHMMModel([f"A{i}" for i in range(n_a)], c, init, trans)
        H = 12
        # Warmup
        _ = m.first_hit_tables(H)
        t0 = time.perf_counter()
        reps = 10 if n_a <= 64 else 3
        for _ in range(reps):
            _ = m.first_hit_tables(H)
        ms = (time.perf_counter() - t0) / reps * 1000.0
        out.append({"n_agents": n_a, "c": c, "S": S, "H": H, "H_S2_A_ops": H * S * S * n_a, "time_ms": ms})
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    trace_csv = V2_RES / "first_hitting_trace.csv"
    by_h_csv = V2_RES / "first_hitting_by_horizon.csv"
    by_t_csv = V2_RES / "first_hitting_by_target.csv"
    comp_json = V2_RES / "first_hitting_complexity.json"

    if args.resume and trace_csv.exists() and by_h_csv.exists() and by_t_csv.exists():
        print("[SKIP] first_hitting audit outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    trace_rows = generate_human_verifiable_trace()
    with trace_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trace_rows[0].keys()))
        w.writeheader()
        w.writerows(trace_rows)

    tasks = [(s, L, 600, 1000) for L in (2, 4, 8) for s in range(args.seeds)]
    all_h, all_t = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for rh, rt in pool.map(_eval_fh_seed, tasks):
            all_h.extend(rh)
            all_t.extend(rt)

    grp = {}
    for r in all_h:
        grp.setdefault((r["L"], r["pos_label"], r["pos"], r["model"], r["H"], r["metric_group"]), []).append(r["cdf_brier"])
    sum_h = []
    for (L, pl, pos, m, H, mg), vals in sorted(grp.items()):
        st = cc.paired_bootstrap_ci(vals, n_boot=3000, seed=2025)
        sum_h.append({
            "L": L, "pos_label": pl, "pos": pos, "model": m, "H": H, "metric_group": mg, "n_seeds": len(vals),
            "cdf_brier_mean": st["mean"], "cdf_brier_sd": st["sd"],
            "cdf_brier_ci_lo": st["ci_lo"], "cdf_brier_ci_hi": st["ci_hi"],
        })
    with by_h_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_h[0].keys()))
        w.writeheader()
        w.writerows(sum_h)
    with by_t_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_t[0].keys()))
        w.writeheader()
        w.writerows(all_t)

    comp = benchmark_fh_complexity()
    comp_json.write_text(json.dumps(comp, indent=2) + "\n")

    print(f"[First-Hitting Audit DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Metric B (Branch Exits ONLY) at L=4 across H=4 vs H=5 (post_Bi t=0 vs post_S1 t=1 vs midpoint vs pre_exit) ===")
    for pl in ("post_Bi(t=0)", "post_S1(t=1)", "midpoint", "pre_exit(t=L)"):
        for H in (4, 5):
            parts = []
            for m in ("Analytical-Oracle", "Markov-1", "Cloned-HMM(c=4)", "Cloned-HMM(c=6)"):
                r = next(x for x in sum_h if x["L"]==4 and x["pos_label"]==pl and x["H"]==H and x["metric_group"]=="MetricB_BranchExitsOnly" and x["model"]==m)
                parts.append(f"{m}={r['cdf_brier_mean']:.4f}")
            print(f"  {pl:14s} H={H}: " + " | ".join(parts))


if __name__ == "__main__":
    main()
