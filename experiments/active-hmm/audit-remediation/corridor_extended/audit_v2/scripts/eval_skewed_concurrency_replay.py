#!/usr/bin/env python3
"""Audit v2 Supplement — Skewed-Branch Multi-Workflow Concurrent KV-Cache Replay
Directly testing Introduction Figure 1(b): when W concurrent workflows have
skewed branch popularity (e.g., 8 workflows heading to a hot branch vs 1 workflow
to a cold branch), two prefixes can have the SAME minimum step distance (MinDist)
yet vastly different true aggregate reuse demand V(a).

Evaluates 4 branch-skew regimes under tight GPU cache capacity (K/WS in {0.35, 0.50})
and W in {8, 16, 32} over 20 paired seeds:
  - uniform_B4:        B=4, P(B) = [0.25, 0.25, 0.25, 0.25]
  - moderate_skew_B4:  B=4, P(B) = [0.55, 0.25, 0.12, 0.08]
  - heavy_skew_B4:     B=4, P(B) = [0.70, 0.14, 0.10, 0.06]
  - zipf_B8:           B=8, P(B_i) proportional to 1 / (i+1)^1.35 (32 distinct roles!)

Compares:
  1. LRU
  2. Markov-1 + V(a)
  3. Cloned-HMM(c=B+2) + Agg-A (MinDist — KVFlow-style min step distance)
  4. Cloned-HMM(c=B+2) + Agg-B (SumNext — myopic 1-step sum)
  5. Cloned-HMM(c=B+2) + Agg-C (ProbAnyH — 1 - prod(1-F_H))
  6. Cloned-HMM(c=B+2) + Agg-D (Discounted Demand V(a) — OURS)
  7. Oracle-A + Agg-A (MinDist)
  8. Oracle-A + Agg-D (V(a))
  9. Oracle-B (Clairvoyant Belady MIN)

Outputs:
  audit_v2/results/replay_skewed_concurrency.csv
  audit_v2/figures/figG_skewed_concurrency_demand.{pdf,png}
  audit_v2/figures/plot_data/figG_skewed_concurrency_demand.csv
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import csv
from pathlib import Path
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V2_SCRIPTS = Path(__file__).resolve().parent
V2_ROOT = V2_SCRIPTS.parent
V2_RES = V2_ROOT / "results"
V2_FIG = V2_ROOT / "figures"
V2_PLOTDATA = V2_FIG / "plot_data"
EXT_ROOT = V2_ROOT.parent

sys.path.insert(0, str(EXT_ROOT / "scripts"))
sys.path.insert(0, str(V2_SCRIPTS))
import corridor_core as cc
import eval_strong_baseline_replay as rep

H_DEFAULT = 12
GAMMA_DEFAULT = 0.75

REGIMES = {
    "uniform_B4": (4, np.array([0.25, 0.25, 0.25, 0.25])),
    "moderate_skew_B4": (4, np.array([0.55, 0.25, 0.12, 0.08])),
    "heavy_skew_B4": (4, np.array([0.70, 0.14, 0.10, 0.06])),
    "zipf_B8": (8, (1.0 / (np.arange(1, 9, dtype=np.float64) ** 1.35)) / np.sum(1.0 / (np.arange(1, 9, dtype=np.float64) ** 1.35))),
}


def sample_skewed_episodes(
    n_train: int, n_test: int, B: int, L: int, branch_probs: np.ndarray, p_diag: float, seed: int
) -> tuple[list[list[str]], list[list[str]], list[str], list[str], np.ndarray]:
    rng = np.random.default_rng(seed)
    domains = cc.branch_names(B)
    Q_true = cc.protocol_b_true_Q(B, p_diag)
    shared = [f"SharedTool_{i+1}" for i in range(L)]

    def gen(n: int):
        bs = rng.choice(B, size=n, p=branch_probs)
        eps = []
        for b in bs:
            y = int(rng.choice(B, p=Q_true[b]))
            eps.append([f"Planner_{domains[b]}"] + shared + [f"Analyst_{domains[y]}", f"Summary_{domains[y]}"])
        return eps

    train = gen(n_train)
    test = gen(n_test)
    vocab = sorted(
        [f"Planner_{d}" for d in domains]
        + shared
        + [f"Analyst_{d}" for d in domains]
        + [f"Summary_{d}" for d in domains]
    )
    return train, test, vocab, domains, Q_true


def _run_one_seed(args):
    regime_name, seed, n_train, n_test_ep = args
    B, b_probs = REGIMES[regime_name]
    L = 4
    c_hmm = B + 2  # Mild over-parameterization c > B (6 for B=4, 10 for B=8)
    train, test, vocab, domains, Q_true = sample_skewed_episodes(
        n_train, n_test_ep, B, L, b_probs, 0.9, seed=710000 + B * 10000 + seed
    )
    ws = len(vocab)  # 16 for B=4, 28 for B=8
    smooth = 0.05 / ws

    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train)
    hmm, _ = cc.fit_cloned_hmm_restarts(
        train, vocab, clones=c_hmm, iterations=150, restarts=8,
        smoothing=0.05, init_mode="dirichlet_1.0",
        base_init_seed=7100000 + B * 100000 + seed * 100,
    )

    p_mk1 = rep.MarkovPredictor("Markov-1", mk1, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)
    p_hmm = rep.ClonedHMMPredictor(f"Cloned-HMM(c={c_hmm})", hmm, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)
    p_oraA = rep.AnalyticalOrRulePredictor("Oracle-A", Q_true, vocab, domains, L, H_DEFAULT, GAMMA_DEFAULT)

    # Tight capacities where hot vs cold branch prefixes actively compete for GPU slots
    k_specs = [(0.35, max(5, int(round(0.35 * ws)))), (0.50, int(round(0.50 * ws)))]
    out = []
    for W in (8, 16, 32):
        stream = rep.build_concurrent_stream(test, W=W, rng_seed=720000 + W * 1000 + B * 100 + seed)
        t_sha = rep.hash_stream(stream)
        next_occ = rep.precompute_belady_next_occ(stream)
        for ratio, K in k_specs:
            configs = [
                ("LRU", "LRU", None, "LRU"),
                ("Markov-1 + V(a)", "PRED", p_mk1, "agg_D_discounted_V"),
                ("Cloned-HMM + Agg-A(MinDist)", "PRED", p_hmm, "agg_A_min_dist"),
                ("Cloned-HMM + Agg-B(SumNext)", "PRED", p_hmm, "agg_B_sum_next"),
                ("Cloned-HMM + Agg-C(ProbAnyH)", "PRED", p_hmm, "agg_C_prob_any_H"),
                ("Cloned-HMM + Agg-D(V(a))", "PRED", p_hmm, "agg_D_discounted_V"),
                ("Oracle-A + Agg-A(MinDist)", "PRED", p_oraA, "agg_A_min_dist"),
                ("Oracle-A + Agg-D(V(a))", "PRED", p_oraA, "agg_D_discounted_V"),
                ("Oracle-B-Belady-MIN", "BELADY", None, "BELADY"),
            ]
            for pname, ptype, pobj, agg in configs:
                res = rep.simulate_cache_replay(stream, test, vocab, K, ptype, pobj, agg, next_occ, H_DEFAULT)
                out.append({
                    "regime": regime_name,
                    "B": B,
                    "L": L,
                    "W": W,
                    "working_set": ws,
                    "K_over_WS": ratio,
                    "K": K,
                    "seed": seed,
                    "trace_sha256": t_sha,
                    "policy": pname,
                    "agg_mode": agg,
                    "request_hit_rate": res["request_hit_rate"],
                    "token_weighted_hit_rate": res["token_weighted_hit_rate"],
                    "miss_rate": res["miss_rate"],
                })
    return out


def plot_figG(summary_rows: list[dict]):
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8.5,
        "axes.titlesize": 9.3,
        "axes.labelsize": 8.5,
        "xtick.labelsize": 7.8,
        "ytick.labelsize": 7.8,
        "legend.fontsize": 6.9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.28,
        "savefig.bbox": "tight",
        "pdf.fonttype": 42,
    })

    regimes = ["uniform_B4", "moderate_skew_B4", "heavy_skew_B4", "zipf_B8"]
    r_labels = ["Uniform\n($B=4$)", "Moderate Skew\n($B=4$)", "Heavy Skew\n($B=4$, 70/14/10/6)", "Zipf($1.35$)\n($B=8$, 28 roles)"]
    pols = [
        ("LRU", "#777777"),
        ("Markov-1 + V(a)", "#D55E00"),
        ("Cloned-HMM + Agg-A(MinDist)", "#E69F00"),
        ("Cloned-HMM + Agg-C(ProbAnyH)", "#CC79A7"),
        ("Cloned-HMM + Agg-D(V(a))", "#0072B2"),
        ("Oracle-B-Belady-MIN", "#111111"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.6, 3.4), sharey=False)
    plot_rows = []
    for ax, ratio, title in [
        (axes[0], 0.35, "A. Tight Cache ($W=16, K/\\mathrm{WS}=0.35$)"),
        (axes[1], 0.50, "B. Moderate Cache ($W=16, K/\\mathrm{WS}=0.50$)"),
    ]:
        x = np.arange(len(regimes))
        w = 0.13
        for idx, (pname, col) in enumerate(pols):
            ys, errs_lo, errs_hi = [], [], []
            for rg in regimes:
                r = next(
                    xrow for xrow in summary_rows
                    if xrow["regime"] == rg and int(xrow["W"]) == 16
                    and abs(float(xrow["K_over_WS"]) - ratio) < 1e-6 and xrow["policy"] == pname
                )
                y = float(r["request_hit_rate_mean"]) * 100.0
                lo = float(r["request_hit_rate_ci_lo"]) * 100.0
                hi = float(r["request_hit_rate_ci_hi"]) * 100.0
                ys.append(y); errs_lo.append(max(0.0, y - lo)); errs_hi.append(max(0.0, hi - y))
                plot_rows.append({
                    "K_over_WS": ratio, "regime": rg, "policy": pname,
                    "hit_pct": y, "ci_lo": lo, "ci_hi": hi,
                    "tok_hit_pct": float(r["token_weighted_hit_rate_mean"]) * 100.0,
                })
            offset = (idx - (len(pols) - 1) / 2.0) * w
            ax.bar(x + offset, ys, width=w, color=col, yerr=[errs_lo, errs_hi], capsize=1.8, label=pname)
        ax.set_xticks(x)
        ax.set_xticklabels(r_labels)
        ax.set_ylabel("Request Cache Hit Rate (%)")
        ax.set_title(title)
        ax.set_ylim(35, 95)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, frameon=False)
    fig.tight_layout()
    V2_FIG.mkdir(parents=True, exist_ok=True)
    V2_PLOTDATA.mkdir(parents=True, exist_ok=True)
    fig.savefig(V2_FIG / "figG_skewed_concurrency_demand.pdf")
    fig.savefig(V2_FIG / "figG_skewed_concurrency_demand.png", dpi=300)
    plt.close(fig)
    with (V2_PLOTDATA / "figG_skewed_concurrency_demand.csv").open("w", newline="") as f:
        w_csv = csv.DictWriter(f, fieldnames=list(plot_rows[0].keys()))
        w_csv.writeheader()
        w_csv.writerows(plot_rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=20)
    p.add_argument("--n-train", type=int, default=800)
    p.add_argument("--n-test-ep", type=int, default=160)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    out_csv = V2_RES / "replay_skewed_concurrency.csv"
    if args.resume and out_csv.exists():
        rows = list(csv.DictReader(out_csv.open()))
        plot_figG(rows)
        print("[SKIP] Re-plotted figG from existing replay_skewed_concurrency.csv")
        return

    t0 = time.perf_counter()
    tasks = [(rg, s, args.n_train, args.n_test_ep) for rg in REGIMES.keys() for s in range(args.seeds)]
    raw = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_run_one_seed, tasks):
            raw.extend(res)

    # Group and paired-bootstrap summarize
    grp = defaultdict(list)
    for r in raw:
        grp[(r["regime"], r["B"], r["W"], r["K_over_WS"], r["K"], r["policy"], r["agg_mode"])].append(r)

    # Pre-index MinDist & Markov-1 for paired gains
    summary = []
    for (rg, B, W, ratio, K, pol, agg), items in sorted(grp.items()):
        hr = np.array([x["request_hit_rate"] for x in items])
        thr = np.array([x["token_weighted_hit_rate"] for x in items])
        mr = np.array([x["miss_rate"] for x in items])
        md_items = grp[(rg, B, W, ratio, K, "Cloned-HMM + Agg-A(MinDist)", "agg_A_min_dist")]
        md_hr = np.array([x["request_hit_rate"] for x in md_items])
        mk_items = grp[(rg, B, W, ratio, K, "Markov-1 + V(a)", "agg_D_discounted_V")]
        mk_hr = np.array([x["request_hit_rate"] for x in mk_items])
        st = cc.paired_bootstrap_ci(hr.tolist(), n_boot=2500, seed=5500 + W + K)
        st_diff = cc.paired_bootstrap_ci((hr - md_hr).tolist(), n_boot=2500, seed=5600 + W + K)
        summary.append({
            "regime": rg, "B": B, "W": W, "working_set": items[0]["working_set"],
            "K_over_WS": ratio, "K": K, "n_seeds": len(items),
            "policy": pol, "agg_mode": agg,
            "request_hit_rate_mean": st["mean"],
            "request_hit_rate_sd": st["sd"],
            "request_hit_rate_ci_lo": st["ci_lo"],
            "request_hit_rate_ci_hi": st["ci_hi"],
            "token_weighted_hit_rate_mean": float(np.mean(thr)),
            "miss_rate_mean": float(np.mean(mr)),
            "gain_vs_MinDist_pp": st_diff["mean"] * 100.0,
            "gain_vs_MinDist_ci_lo_pp": st_diff["ci_lo"] * 100.0,
            "gain_vs_MinDist_ci_hi_pp": st_diff["ci_hi"] * 100.0,
            "gain_vs_Markov1_pp": float(np.mean(hr - mk_hr)) * 100.0,
        })

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader()
        w.writerows(summary)

    plot_figG(summary)
    print(f"[Skewed Concurrency Replay DONE in {time.perf_counter()-t0:.1f}s]")
    for ratio in (0.35, 0.50):
        print(f"\n=== W=16, K/WS={ratio:.2f} ===")
        for rg in REGIMES.keys():
            print(f"  -- {rg} --")
            for r in summary:
                if r["regime"] == rg and r["W"] == 16 and abs(r["K_over_WS"] - ratio) < 1e-6:
                    print(
                        f"    {r['policy']:<30s} hit={r['request_hit_rate_mean']*100:5.2f}% "
                        f"tok={r['token_weighted_hit_rate_mean']*100:5.2f}% "
                        f"vs_MinDist={r['gain_vs_MinDist_pp']:+5.2f}pp "
                        f"[{r['gain_vs_MinDist_ci_lo_pp']:+5.2f},{r['gain_vs_MinDist_ci_hi_pp']:+5.2f}]"
                    )


if __name__ == "__main__":
    main()
