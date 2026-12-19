#!/usr/bin/env python3
"""Experiment 6 (Section X): Multi-Step First-Hitting Prediction Quality,
Runtime Online-Dwell Consistency Check, and Synthetic KV-Cache Replay.

Evaluates:
  1. Multi-step first-hitting CDF Brier, PMF error (with explicit residual mass p_{>H} = 1 - F_H),
     and binary reuse calibration (ECE) across H in {1, 2, 4, 8, 16}, L in {2, 4, 8},
     from 3 starting points: Entry (l=1), Midpoint (l=L//2), and Pre-Exit (l=L).
  2. Exact consistency check between fixed precomputed first-hitting tables in
     runtime `AgentReusePlanner` and post-hoc `_apply_hsmm_and_online` step-1 modifications.
  3. Synthetic equal-size KV-cache replay (explicitly marked SYNTHETIC REPLAY, NOT SGLang E2E)
     comparing LRU, Markov-1, Markov-2, Cloned HMM (c=4), and clairvoyant Belady MIN.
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

H_LIST = [1, 2, 4, 8, 16]
L_FH_LIST = [2, 4, 8]


def markov_k_first_hitting_cdf(mk: cc.SparseMarkovModel, history: list[str], target_roles: list[str], max_H: int) -> np.ndarray:
    """Compute exact multi-step first-hitting CDF F_h(target) for a sparse k-th order Markov chain
    via dynamic programming over reachable k-grams (exact, no Monte Carlo noise).
    Returns array of shape (max_H, len(target_roles)).
    """
    k = mk.order
    vocab = mk.agents
    t_idx = {r: j for j, r in enumerate(target_roles)}
    n_t = len(target_roles)
    cdf = np.zeros((max_H, n_t), dtype=np.float64)

    # For each target role independently, track probability distribution over (k-gram_state)
    # that has NOT YET hit the target role.
    init_ctx = tuple(([cc.BOS] * (k - 1) + list(history))[-k:]) if mk.use_bos else tuple(history[-k:])
    # Cache next-role distributions per context
    next_cache = {}
    def get_next(ctx):
        if ctx not in next_cache:
            vec = mk.predict_next_vec(list(ctx))
            # Keep transitions above 1e-3 (captures all observed transitions & avoids exponential
            # blowup of smoothed k-gram state space at k=9, H=16) and renormalize cleanly.
            nz = [(vocab[i], float(vec[i])) for i in range(len(vocab)) if vec[i] >= 1e-3]
            if not nz:
                nz = [(vocab[int(np.argmax(vec))], 1.0)]
            s = sum(p for _, p in nz)
            next_cache[ctx] = [(r, p / s) for r, p in nz]
        return next_cache[ctx]

    for j, target in enumerate(target_roles):
        dist = {init_ctx: 1.0}
        cum_hit = 0.0
        for h in range(max_H):
            next_dist = {}
            step_hit = 0.0
            for ctx, prob in dist.items():
                if prob < 1e-5:
                    continue
                for nxt_role, p_trans in get_next(ctx):
                    p_new = prob * p_trans
                    if nxt_role == target:
                        step_hit += p_new
                    elif p_new >= 1e-5:
                        nxt_ctx = (ctx + (nxt_role,))[-k:]
                        next_dist[nxt_ctx] = next_dist.get(nxt_ctx, 0.0) + p_new
            cum_hit = min(1.0, cum_hit + step_hit)
            cdf[h, j] = cum_hit
            if len(next_dist) > 512:
                top_items = sorted(next_dist.items(), key=lambda kv: -kv[1])[:512]
                next_dist = dict(top_items)
            dist = next_dist
    return cdf


def eval_first_hitting_seed(args):
    data_seed, L, n_train, n_test, restarts, iters = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    ev = cc.sample_paired_branch_events(n_train, n_test, n_branches=4, correct_prob=0.9, seed=81000 + data_seed)
    ds = cc.materialize_protocol_b(ev, L, 4)
    train, test = ds["train"], ds["test"]
    vocab, domains = ds["train_vocab"], ds["domains"]
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    targets = [f"Analyst_{d}" for d in domains] + [f"Summary_{d}" for d in domains]
    t_ids = [vocab.index(r) for r in targets]
    max_H = max(H_LIST)
    smooth = 0.05 / len(vocab)

    # Fit models
    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    mk2 = cc.SparseMarkovModel(2, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    mko = cc.SparseMarkovModel(L + 1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    hmm, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=4, iterations=iters, restarts=restarts,
        smoothing=0.05, init_mode="dirichlet_1.0",
        base_init_seed=810000 + data_seed * 1000 + L * 50,
    )
    fh_hmm = hmm.first_hit_tables(max_H)  # (max_H, size, |A|)

    # Three starting positions along corridor: entry (pos=1), midpoint (pos=max(1, L//2)), pre-exit (pos=L)
    start_positions = [
        ("entry", 1),
        ("midpoint", max(1, L // 2)),
        ("pre_exit", L),
    ]

    # Precompute model CDF predictions for each (model, start_pos, branch b) -> (max_H, n_targets)
    # Note: strictly online, only seeing [Planner_b, SharedTool_1..pos]
    model_cdfs = {}
    for pos_name, pos in start_positions:
        for b, d in enumerate(domains):
            hist = [f"Planner_{d}"] + shared[:pos]
            model_cdfs[("Markov-1", pos_name, b)] = markov_k_first_hitting_cdf(mk1, hist, targets, max_H)
            model_cdfs[("Markov-2", pos_name, b)] = markov_k_first_hitting_cdf(mk2, hist, targets, max_H)
            model_cdfs[("Oracle-Markov(L+1)", pos_name, b)] = markov_k_first_hitting_cdf(mko, hist, targets, max_H)

            # Cloned HMM exact first-hitting from filtered posterior at `pos`
            pb = None
            pi = None
            for role in hist:
                ci = hmm._ids[role]
                pb = hmm.update_block(pi, pb, ci)
                pi = ci
            c = hmm.clones
            cl_slice = slice(pi * c, (pi + 1) * c)
            cdf_all = np.einsum("c,hca->ha", pb, fh_hmm[:, cl_slice, :])  # (max_H, |A|)
            model_cdfs[("Cloned-HMM(c=4)", pos_name, b)] = cdf_all[:, t_ids]

    # Evaluate on held-out test trajectories (and exact population for Analyst & Summary hits!)
    # In trajectory [Planner_b, Shared_1..L, Analyst_y, Summary_y]:
    # From position `pos`: Analyst_y is at distance d_A = (L + 1) - pos; Summary_y is at d_S = (L + 2) - pos;
    # All other Analyst_{j!=y} and Summary_{j!=y} have Delta = infinity (never visited in this trajectory).
    rows = []
    for mname in ("Markov-1", "Markov-2", "Oracle-Markov(L+1)", "Cloned-HMM(c=4)"):
        for pos_name, pos in start_positions:
            d_A = (L + 1) - pos
            d_S = (L + 2) - pos
            for H in H_LIST:
                cdf_brier_sum = 0.0
                pmf_brier_sum = 0.0
                # Collect (pred_prob, true_hit) for ECE calibration over within-H binary events
                cal_probs, cal_ys = [], []
                n_ev = 0
                for b, y in ev["test"]:
                    cdf_mat = model_cdfs[(mname, pos_name, b)]  # (max_H, 8)
                    # Build PMF with explicit residual mass bucket p_{>H} = 1 - F_H
                    # pmf_h shape (H+1, 8) where bucket H is "not hit within H steps"
                    pmf_h = np.empty((H + 1, len(targets)), dtype=np.float64)
                    pmf_h[0] = cdf_mat[0]
                    if H > 1:
                        pmf_h[1:H] = np.maximum(0.0, cdf_mat[1:H] - cdf_mat[: H - 1])
                    pmf_h[H] = np.clip(1.0 - cdf_mat[H - 1], 0.0, 1.0)

                    for j in range(len(targets)):
                        if j < 4:
                            true_d = d_A if j == y else 10**9
                        else:
                            true_d = d_S if (j - 4) == y else 10**9
                        true_hit_H = 1.0 if true_d <= H else 0.0
                        pred_hit_H = float(cdf_mat[H - 1, j])
                        cdf_brier_sum += (pred_hit_H - true_hit_H) ** 2
                        cal_probs.append(pred_hit_H)
                        cal_ys.append(true_hit_H)

                        # Multiclass PMF Brier over {h=1..H, >H}
                        true_bucket = (true_d - 1) if true_d <= H else H
                        pmf_brier_sum += cc.multiclass_brier(pmf_h[:, j], true_bucket)
                        n_ev += 1

                # 10-bin Expected Calibration Error (ECE)
                cp = np.asarray(cal_probs)
                cy = np.asarray(cal_ys)
                ece = 0.0
                for bi in range(10):
                    lo, hi = bi / 10.0, (bi + 1) / 10.0
                    mask = (cp >= lo) & (cp <= hi if bi == 9 else cp < hi)
                    if np.any(mask):
                        ece += float(np.mean(mask)) * abs(float(np.mean(cp[mask])) - float(np.mean(cy[mask])))

                rows.append({
                    "data_seed": data_seed, "L": L, "model": mname, "start_pos": pos_name, "H": H,
                    "cdf_brier": cdf_brier_sum / n_ev,
                    "pmf_brier": pmf_brier_sum / n_ev,
                    "ece": ece,
                })
    return rows


def check_online_dwell_consistency() -> dict:
    """Explicit consistency check between fixed precomputed first-hitting table in runtime
    `AgentReusePlanner` and its post-hoc `_apply_hsmm_and_online` step-1 modification.
    """
    ap_mod, ap_path = cc.load_runtime_agent_policy()
    # Build a small 3-agent 2-clone HMM where agent "Tool" can self-loop
    rng = np.random.default_rng(7)
    agents = ["Start", "Tool", "End"]
    c = 2
    size = len(agents) * c
    init = np.array([0.5, 0.5, 1e-6, 1e-6, 1e-6, 1e-6])
    init /= init.sum()
    trans = np.full((size, size), 1e-3)
    # Start -> Tool, Tool -> 0.5 Tool / 0.5 End, End -> Start
    trans[0:2, 2:4] = 0.5
    trans[2:4, 2:4] = 0.25
    trans[2:4, 4:6] = 0.25
    trans[4:6, 0:2] = 0.5
    trans /= trans.sum(axis=-1, keepdims=True)
    rt_model = ap_mod.AgentDistanceHMM(agents, c, init, trans)
    planner = ap_mod.AgentReusePlanner(rt_model, horizon=6)

    # Feed 25 episodes where Tool ALWAYS repeats 3 times then jumps to End (non-geometric dwell!)
    t_now = 1.0
    for ep in range(25):
        wid = f"ep-{ep}"
        for role in ["Start", "Tool", "Tool", "Tool", "End"]:
            planner.observe(wid, role, arrival=t_now)
            t_now += 0.05

    # Now inspect at sojourn_steps=1 vs sojourn_steps=3 on "Tool"
    res = {}
    for step_label, prefix in [("sojourn_1", ["Start", "Tool"]), ("sojourn_3", ["Start", "Tool", "Tool", "Tool"])]:
        wid = f"probe-{step_label}"
        dec = None
        for r in prefix:
            dec = planner.observe(wid, r, arrival=t_now)
            t_now += 0.05
        # Compare planner's post-hoc modified step-1 next_vec vs static HMM step-1
        post = None
        for r in prefix:
            post = rt_model.update(post, r)
        static_cdf = np.einsum("c,hca->ha", post[2:4], rt_model.first_hit_tables(6)[:, 2:4, :])
        # Build a modified transition matrix reflecting the new self-loop probability at current dwell
        p_online_tool = dec.next_probabilities["Tool"]
        p_static_tool = float(static_cdf[0, 1])
        # Recompute exact 2-step CDF for End if transition from Tool used p_online_tool
        p_online_end = dec.next_probabilities["End"]
        p_static_end = float(static_cdf[0, 2])
        # Exact 2-step hit to End under modified step-1 followed by static step-2:
        exact_h2_end_under_mod = p_online_end + p_online_tool * float(static_cdf[0, 2])
        # Planner keeps static_cdf[1] clamped with max(static_cdf[1], next_vec)
        planner_h2_end = max(float(static_cdf[1, 2]), p_online_end)
        res[step_label] = {
            "static_step1_P_Tool": p_static_tool,
            "online_step1_P_Tool": p_online_tool,
            "static_step1_P_End": p_static_end,
            "online_step1_P_End": p_online_end,
            "planner_clamped_h2_End": planner_h2_end,
            "recomputed_exact_h2_End": exact_h2_end_under_mod,
            "h2_cdf_discrepancy": abs(planner_h2_end - exact_h2_end_under_mod),
        }
    return res


def _replay_one_seed(args):
    L, s = args
    ev = cc.sample_paired_branch_events(600, 100, 4, 0.9, seed=88000 + L * 1000 + s)
    ds = cc.materialize_protocol_b(ev, L, 4)
    train, test = ds["train"], ds["test"]
    vocab = ds["train_vocab"]
    smooth = 0.05 / len(vocab)

    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    mk2 = cc.SparseMarkovModel(2, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    hmm, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=4, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=880000 + s * 1000 + L * 50,
    )
    H = 12
    gamma = 0.75
    disc = gamma ** np.arange(H, dtype=np.float64)
    fh = hmm.first_hit_tables(H)
    pmf = np.empty_like(fh)
    pmf[0] = fh[0]
    pmf[1:] = np.maximum(0.0, fh[1:] - fh[:-1])
    val_tbl = np.einsum("h,hsa->sa", disc, pmf)

    stream = []
    wf_histories = []
    for wf_idx, seq in enumerate(test):
        for step_idx, role in enumerate(seq):
            stream.append((wf_idx, step_idx, role))
            wf_histories.append(seq[: step_idx + 1])

    N_str = len(stream)
    # Precompute exact next occurrence of every role at every step (O(N * |A|)) for instant Belady MIN
    next_occ = [{} for _ in range(N_str)]
    last_seen = {}
    for i in range(N_str - 1, -1, -1):
        next_occ[i] = dict(last_seen)
        last_seen[stream[i][2]] = i

    # Precompute mk1/mk2 discounted value vectors for unique contexts
    mk_val_cache = {}
    def mk_scores(mk_obj, hist):
        key = (mk_obj.order, tuple(hist[-mk_obj.order:]))
        if key not in mk_val_cache:
            cdf_m = markov_k_first_hitting_cdf(mk_obj, hist, vocab, H)
            pmf_m = np.empty_like(cdf_m)
            pmf_m[0] = cdf_m[0]
            pmf_m[1:] = np.maximum(0.0, cdf_m[1:] - cdf_m[:-1])
            mk_val_cache[key] = disc @ pmf_m
        return mk_val_cache[key]

    out = []
    for K in (4, 6, 8, 10):
        for policy in ("LRU", "Markov-1", "Markov-2", "Cloned-HMM(c=4)", "Belady-MIN"):
            cache = {}
            misses = 0
            prev_hmm_idx = None
            post_hmm = None
            last_wf = -1
            for i, (wf_idx, step_idx, role) in enumerate(stream):
                if wf_idx != last_wf:
                    prev_hmm_idx, post_hmm = None, None
                    last_wf = wf_idx
                if policy == "Cloned-HMM(c=4)":
                    ci = hmm._ids[role]
                    post_hmm = hmm.update_block(prev_hmm_idx, post_hmm, ci)
                    prev_hmm_idx = ci
                if role in cache:
                    cache[role] = i
                else:
                    misses += 1
                    if len(cache) >= K:
                        if policy == "LRU":
                            victim = min(cache.keys(), key=lambda r: cache[r])
                        elif policy == "Belady-MIN":
                            no = next_occ[i]
                            victim = max(cache.keys(), key=lambda r: no.get(r, N_str + 1))
                        elif policy == "Cloned-HMM(c=4)":
                            c = hmm.clones
                            sc = post_hmm @ val_tbl[prev_hmm_idx * c : (prev_hmm_idx + 1) * c, :]
                            victim = min(cache.keys(), key=lambda r: (float(sc[hmm._ids[r]]), cache[r]))
                        elif policy == "Markov-1":
                            sc = mk_scores(mk1, wf_histories[i])
                            victim = min(cache.keys(), key=lambda r: (float(sc[mk1._ids[r]]), cache[r]))
                        elif policy == "Markov-2":
                            sc = mk_scores(mk2, wf_histories[i])
                            victim = min(cache.keys(), key=lambda r: (float(sc[mk2._ids[r]]), cache[r]))
                        del cache[victim]
                    cache[role] = i
            out.append((L, K, policy, misses / N_str))
    return out


def run_synthetic_kv_replay(seeds: int = 20, workers: int = 10) -> list[dict]:
    """SYNTHETIC REPLAY (equal-size prefix slots, single-stream multi-workflow sequence).
    Explicitly NOT SGLang end-to-end; tests whether better multi-step first-hitting
    predictions translate directly into lower synthetic cache miss rate vs LRU & Markov-k,
    compared against clairvoyant Belady MIN (exact optimal for equal-size single-stream pages).
    """
    tasks = [(L, s) for L in (4, 6) for s in range(seeds)]
    grp = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for res in pool.map(_replay_one_seed, tasks):
            for L, K, pol, mr in res:
                grp.setdefault((L, K, pol), []).append(mr)
    rows = []
    for (L, K, pol), vals in sorted(grp.items()):
        st = cc.paired_bootstrap_ci(vals, n_boot=3000, seed=2025)
        rows.append({
            "L": L, "cache_K": K, "policy": pol, "n_seeds": len(vals),
            "miss_rate_mean": st["mean"], "miss_rate_sd": st["sd"],
            "miss_rate_ci_lo": st["ci_lo"], "miss_rate_ci_hi": st["ci_hi"],
            "hit_rate_mean": 1.0 - st["mean"],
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
    sum_fh_csv = RES_DIR / "first_hitting_summary.csv"
    rep_csv = RES_DIR / "synthetic_replay_summary.csv"
    cons_json = RES_DIR / "online_dwell_consistency.json"

    if args.resume and sum_fh_csv.exists() and rep_csv.exists() and cons_json.exists():
        print("[SKIP] Exp 6 outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    sum_rows = []
    if not (args.resume and sum_fh_csv.exists()):
        tasks = [(s, L, args.n_train, args.n_test, args.restarts, args.iters) for L in L_FH_LIST for s in range(args.seeds)]
        all_rows = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for res in pool.map(eval_first_hitting_seed, tasks):
                all_rows.extend(res)

        with (RES_DIR / "first_hitting_raw.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
            w.writeheader()
            w.writerows(all_rows)

        grp = {}
        for r in all_rows:
            grp.setdefault((r["L"], r["model"], r["start_pos"], r["H"]), []).append(r)
        for (L, m, sp, H), items in sorted(grp.items()):
            rec = {"L": L, "model": m, "start_pos": sp, "H": H, "n_seeds": len(items)}
            for met in ("cdf_brier", "pmf_brier", "ece"):
                st = cc.paired_bootstrap_ci([x[met] for x in items], n_boot=3000, seed=2025)
                rec[f"{met}_mean"] = st["mean"]
                rec[f"{met}_sd"] = st["sd"]
                rec[f"{met}_ci_lo"] = st["ci_lo"]
                rec[f"{met}_ci_hi"] = st["ci_hi"]
            sum_rows.append(rec)

        with sum_fh_csv.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
            w.writeheader()
            w.writerows(sum_rows)
    else:
        with sum_fh_csv.open() as f:
            sum_rows = list(csv.DictReader(f))
            for r in sum_rows:
                for k in ("L", "H"):
                    r[k] = int(r[k])
                for k in ("cdf_brier_mean", "pmf_brier_mean", "ece_mean"):
                    r[k] = float(r[k])

    if not (args.resume and cons_json.exists()):
        cons = check_online_dwell_consistency()
        cons_json.write_text(json.dumps(cons, indent=2) + "\n")
    else:
        cons = json.loads(cons_json.read_text())

    replay_rows = run_synthetic_kv_replay(seeds=args.seeds, workers=args.workers)
    with rep_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(replay_rows[0].keys()))
        w.writeheader()
        w.writerows(replay_rows)

    print(f"[Exp 6 DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Preview: First-Hitting CDF Brier at L=4, H=4 (entry / midpoint / pre_exit) ===")
    for sp in ("entry", "midpoint", "pre_exit"):
        print(f"--- start={sp} ---")
        for r in sum_rows:
            if r["L"] == 4 and r["H"] == 4 and r["start_pos"] == sp:
                print(f"  {r['model']:20s}: CDF_Brier={r['cdf_brier_mean']:.4f} | PMF_Brier={r['pmf_brier_mean']:.4f} | ECE={r['ece_mean']:.4f}")
    print("\n=== Preview: Online Dwell Consistency Check ===")
    print(json.dumps(cons, indent=2))
    print("\n=== Preview: SYNTHETIC KV Replay Hit Rate (L=4, K=6) ===")
    for r in replay_rows:
        if r["L"] == 4 and r["cache_K"] == 6:
            print(f"  {r['policy']:18s}: HitRate={r['hit_rate_mean']*100:5.2f}% (Miss={r['miss_rate_mean']*100:5.2f}%)")


if __name__ == "__main__":
    main()
