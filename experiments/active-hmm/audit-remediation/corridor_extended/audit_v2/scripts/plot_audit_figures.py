#!/usr/bin/env python3
"""Audit v2 — Generate all 6 publication-quality ICML/NeurIPS dual-column figures
(PDF + 300-DPI PNG + exact CSV plot-data exports) strictly from real audit_v2 CSVs.

Figures generated in audit_v2/figures/:
  figA_clone_capacity_finite_sample.{pdf,png}
  figB_finite_sample_scaling.{pdf,png}
  figC_optimization_diagnostics.{pdf,png}
  figD_extrapolation_mechanism.{pdf,png}
  figE_first_hitting_horizon.{pdf,png}
  figF_cache_strong_baselines.{pdf,png}
Corresponding CSVs exported to audit_v2/figures/plot_data/.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

V2_SCRIPTS = Path(__file__).resolve().parent
V2_ROOT = V2_SCRIPTS.parent
V2_RES = V2_ROOT / "results"
V2_FIG = V2_ROOT / "figures"
V2_PLOTDATA = V2_FIG / "plot_data"
EXT_RES = V2_ROOT.parent / "results"

# ICML / NeurIPS clean publication typography
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.28,
    "grid.linewidth": 0.6,
    "lines.linewidth": 1.6,
    "lines.markersize": 4.8,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

# Colorblind-safe Okabe-Ito palette
C_BLUE = "#0072B2"
C_ORANGE = "#E69F00"
C_GREEN = "#009E73"
C_RED = "#D55E00"
C_PURPLE = "#CC79A7"
C_CYAN = "#56B4E9"
C_GRAY = "#555555"
C_BLACK = "#111111"


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def save_fig_and_data(fig, stem: str, plot_rows: list[dict]):
    V2_FIG.mkdir(parents=True, exist_ok=True)
    V2_PLOTDATA.mkdir(parents=True, exist_ok=True)
    fig.savefig(V2_FIG / f"{stem}.pdf")
    fig.savefig(V2_FIG / f"{stem}.png", dpi=300)
    plt.close(fig)
    if plot_rows:
        with (V2_PLOTDATA / f"{stem}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(plot_rows[0].keys()))
            w.writeheader()
            w.writerows(plot_rows)


def make_figA():
    """Figure A: Clone Capacity and Finite-Sample Risk (N=60, 600, 5000).
    Combines c in {1,2,3} from Round-1 theory_brier_curves.csv (same Protocol B, explicit
    construction + tight bound) with c in {1,2,3,4,5,6,8,12,16} from finite_sample_em_comparison.csv
    (paired 25-seed single-run R=1 and multi-restart R=10).
    """
    em_rows = load_csv(V2_RES / "finite_sample_em_comparison.csv")
    th_rows = load_csv(V2_RES / "finite_sample_theory.csv")
    th_map = {int(r["N"]): float(r["R_freq_exact"]) for r in th_rows}

    avail_c_by_N = {}
    for r in em_rows:
        avail_c_by_N.setdefault(int(r["N_train"]), set()).add(int(r["c"]))

    fig, axes = plt.subplots(1, 3, figsize=(9.6, 3.0), sharey=True)
    R_BAYES = 1.0 - 0.9**2 - 3.0 * (0.1 / 3.0) ** 2
    rho = 0.9 - 0.1 / 3.0
    plot_rows = []

    for ax, nt in zip(axes, (60, 600, 5000)):
        c_list = sorted(avail_c_by_N.get(nt, set()))
        c_arr = np.array(c_list, dtype=float)
        bound = np.array([R_BAYES + max(4 - c, 0) / 4.0 * (rho ** 2) for c in c_list])

        r1_means, r1_lo, r1_hi = [], [], []
        r10_means, r10_lo, r10_hi = [], [], []
        c_r1, c_r10 = [], []

        em_map = {int(r["c"]): r for r in em_rows if int(r["N_train"]) == nt}
        for c in c_list:
            b_val = R_BAYES + max(4 - c, 0) / 4.0 * (rho ** 2)
            row_rec = {"N_train": nt, "c": c, "R_Bayes": R_BAYES, "tight_bound": b_val,
                       "explicit_construction": b_val, "R_freq_exact": th_map[nt]}
            if c in em_map:
                rr = em_map[c]
                c_r1.append(c)
                r1_means.append(float(rr["em_r1_full_brier_mean"]))
                r1_lo.append(float(rr["em_r1_full_brier_ci_lo"]))
                r1_hi.append(float(rr["em_r1_full_brier_ci_hi"]))
                c_r10.append(c)
                r10_means.append(float(rr["em_r10_full_brier_mean"]))
                r10_lo.append(float(rr["em_r10_full_brier_ci_lo"]))
                r10_hi.append(float(rr["em_r10_full_brier_ci_hi"]))
                row_rec["single_run_EM"] = float(rr["em_r1_full_brier_mean"])
                row_rec["multi_restart_EM"] = float(rr["em_r10_full_brier_mean"])
                row_rec["multi_restart_ci_lo"] = float(rr["em_r10_full_brier_ci_lo"])
                row_rec["multi_restart_ci_hi"] = float(rr["em_r10_full_brier_ci_hi"])
            plot_rows.append(row_rec)

        ax.axhline(R_BAYES, color=C_BLACK, ls="--", lw=1.1, label="Bayes-optimal risk ($R^*=0.1867$)")
        ax.axhline(th_map[nt], color=C_GREEN, ls=":", lw=1.2, label="Empirical freq. $R_{\\mathrm{freq}}(N)$")
        ax.plot(c_arr, bound, color=C_GRAY, ls="-", lw=1.5, marker="s", ms=4.2, label="Tight rep. bound & explicit constr.")
        if c_r1:
            y1 = np.array(r1_means)
            e1 = np.vstack([np.maximum(0.0, y1 - np.array(r1_lo)), np.maximum(0.0, np.array(r1_hi) - y1)])
            ax.errorbar(c_r1, y1, yerr=e1, color=C_RED, marker="^", ls="-.", capsize=2.5, label="Single-run EM ($R=1$)")
        if c_r10:
            y10 = np.array(r10_means)
            e10 = np.vstack([np.maximum(0.0, y10 - np.array(r10_lo)), np.maximum(0.0, np.array(r10_hi) - y10)])
            ax.errorbar(c_r10, y10, yerr=e10, color=C_BLUE, marker="o", ls="-", capsize=2.5, label="Multi-restart EM ($R=10$)")

        ax.axvline(4, color=C_ORANGE, ls="--", lw=0.9, alpha=0.7)
        ax.set_title(f"$N_{{\\mathrm{{train}}}} = {nt}$")
        ax.set_xlabel("Clone count $c$")
        ax.set_xticks(c_list)
        ax.set_ylim(0.15, 0.80)

    axes[0].set_ylabel("Population Multiclass Brier Score")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=3, frameon=False)
    fig.tight_layout()
    save_fig_and_data(fig, "figA_clone_capacity_finite_sample", plot_rows)


def make_figB():
    """Figure B: Finite-Sample Scaling Law (log-log Excess Brier vs N_train)."""
    th_rows = load_csv(V2_RES / "finite_sample_theory.csv")
    mc_rows = load_csv(V2_RES / "finite_sample_monte_carlo.csv")
    em_rows = load_csv(V2_RES / "finite_sample_em_comparison.csv")
    R_BAYES = float(th_rows[0]["R_Bayes"])

    N_th = np.array([int(r["N"]) for r in th_rows], dtype=float)
    ex_exact = np.array([float(r["excess_exact"]) for r in th_rows])
    ex_asym1 = np.array([float(r["excess_asym1"]) for r in th_rows])
    mc_ex = np.array([float(r["mc_mean"]) - R_BAYES for r in mc_rows])

    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    ax.loglog(N_th, ex_exact, color=C_BLACK, lw=1.8, label="Exact Prop. 4: $R_{\\mathrm{freq}}(N) - R^*$")
    ax.loglog(N_th, ex_asym1, color=C_GRAY, ls="--", lw=1.2, label="Leading term: $B R^* / N$")
    ax.scatter(N_th, mc_ex, color=C_GREEN, marker="x", s=34, zorder=5, label="Monte Carlo ($10^5$ trials)")

    styles = {
        4: (C_RED, "^", "-."),
        5: (C_ORANGE, "D", "--"),
        6: (C_PURPLE, "s", "-"),
        8: (C_BLUE, "o", "-"),
    }
    plot_rows = []
    for r_t, r_m in zip(th_rows, mc_rows):
        plot_rows.append({
            "series": "theory_and_mc", "N_train": int(r_t["N"]), "c": "",
            "excess_exact": float(r_t["excess_exact"]),
            "excess_asym1": float(r_t["excess_asym1"]),
            "mc_excess": float(r_m["mc_mean"]) - R_BAYES,
            "em_excess": "", "em_ci_lo": "", "em_ci_hi": "",
        })

    for c_val in (4, 5, 6, 8):
        sub = sorted([r for r in em_rows if int(r["c"]) == c_val], key=lambda x: int(x["N_train"]))
        if not sub:
            continue
        ns = np.array([int(r["N_train"]) for r in sub], dtype=float)
        ex = np.array([max(1e-6, float(r["em_r10_full_brier_mean"]) - R_BAYES) for r in sub])
        lo = np.array([max(1e-6, float(r["em_r10_full_brier_ci_lo"]) - R_BAYES) for r in sub])
        hi = np.array([max(1e-6, float(r["em_r10_full_brier_ci_hi"]) - R_BAYES) for r in sub])
        col, mk, ls = styles[c_val]
        ax.errorbar(ns, ex, yerr=[np.maximum(0.0, ex - lo), np.maximum(0.0, hi - ex)],
                    color=col, marker=mk, ls=ls, capsize=2.2, label=f"Cloned HMM ($c={c_val}, R=10$)")
        for r, n_i, e_i, l_i, h_i in zip(sub, ns, ex, lo, hi):
            plot_rows.append({
                "series": f"cloned_hmm_c{c_val}", "N_train": int(n_i), "c": c_val,
                "excess_exact": "", "excess_asym1": "", "mc_excess": "",
                "em_excess": e_i, "em_ci_lo": l_i, "em_ci_hi": h_i,
            })

    ax.set_xlabel("Training trajectories $N_{\\mathrm{train}}$ (log scale)")
    ax.set_ylabel("Excess Brier over Bayes Risk ($R - R^*$)")
    ax.set_title("Finite-Sample Scaling vs. Optimization Floor ($B=4, L=4$)")
    ax.legend(loc="lower left", frameon=True, framealpha=0.92, ncol=1)
    fig.tight_layout()
    save_fig_and_data(fig, "figB_finite_sample_scaling", plot_rows)


def make_figC():
    """Figure C: Empirical Optimization Diagnostics across c in {4,5,6,8} and N in {60,600,5000}."""
    rows = load_csv(V2_RES / "empirical_optimization_gap.csv")
    fig, axes = plt.subplots(2, 2, figsize=(7.6, 5.2), sharex=True)
    n_styles = {
        60: (C_ORANGE, "s", "--"),
        600: (C_BLUE, "o", "-"),
        5000: (C_GREEN, "^", "-."),
    }
    cs = [4, 5, 6, 8]
    panels = [
        (axes[0, 0], "cond_kl_per_traj", "Cond. Training KL Gap / Traj (nats)", "A. Training Likelihood Gap ($\\ell_{\\mathrm{emp}} - \\ell_{\\mathrm{EM}})/N$"),
        (axes[0, 1], "fro_dist", "$\\|Q_{\\mathrm{EM}} - Q_{\\mathrm{emp}}\\|_F$", "B. Distance to Empirical Estimator"),
        (axes[1, 0], "near_mle_success", "Near-MLE Recovery Rate (%)", "C. Optimization Success Rate ($\\mathrm{KL}/N < 0.01$)"),
        (axes[1, 1], "R_diff_cond", "$R(Q_{\\mathrm{EM}}) - R(Q_{\\mathrm{emp}})$", "D. Population Brier Excess over $Q_{\\mathrm{emp}}$"),
    ]
    for ax, key, ylab, title in panels:
        for nt in (60, 600, 5000):
            sub = [next(r for r in rows if int(r["N_train"]) == nt and int(r["c"]) == c) for c in cs]
            scale = 100.0 if key == "near_mle_success" else 1.0
            y = np.array([float(r[f"{key}_mean"]) * scale for r in sub])
            lo = np.array([float(r[f"{key}_ci_lo"]) * scale for r in sub])
            hi = np.array([float(r[f"{key}_ci_hi"]) * scale for r in sub])
            col, mk, ls = n_styles[nt]
            ax.errorbar(cs, y, yerr=[np.maximum(0.0, y - lo), np.maximum(0.0, hi - y)],
                        color=col, marker=mk, ls=ls, capsize=2.5, label=f"$N={nt}$")
        if key == "R_diff_cond":
            ax.axhline(0.0, color=C_BLACK, ls=":", lw=0.9)
        ax.set_ylabel(ylab)
        ax.set_title(title)
        ax.set_xticks(cs)
    axes[1, 0].set_xlabel("Clone count $c$")
    axes[1, 1].set_xlabel("Clone count $c$")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=3, frameon=False)
    fig.tight_layout()
    save_fig_and_data(fig, "figC_optimization_diagnostics", rows)


def make_figD():
    """Figure D: Extrapolation Mechanism on Repeated Shared Tool (Train L=1..4, Test L=5,6,8)."""
    bo_rows = load_csv(V2_RES / "backoff_diagnostics.csv")
    sb_rows = load_csv(V2_RES / "mixed_length_strong_baselines.csv")
    Ls = [5, 6, 8]

    fig, axes = plt.subplots(2, 2, figsize=(8.2, 5.2))

    # Panel A: Conditional Exit Accuracy by L across strong baselines on C_extrapolation
    ax = axes[0, 0]
    models_a = [
        ("Sparse-Markov-9", C_RED, "x", "--"),
        ("VOM(max=9)", C_ORANGE, "v", ":"),
        ("RLE-Markov(no_count)", C_CYAN, "s", "-."),
        ("Last-NonShared-Rule", C_GRAY, "D", ":"),
        ("Cloned-HMM(c=4)", C_PURPLE, "^", "-"),
        ("Cloned-HMM(c=6)", C_BLUE, "o", "-"),
        ("Cloned-HMM(c=8)", C_GREEN, "P", "--"),
    ]
    plot_rows = []
    for mname, col, mk, ls in models_a:
        ys, los, his = [], [], []
        for Lv in Ls:
            r = next((x for x in sb_rows if x["setting"] == "C_extrapolation" and x["slice"] == f"L={Lv}" and x["model"] == mname), None)
            if r is None:
                continue
            y = float(r["cond_exit_top1_mean"]) * 100.0
            lo = float(r["cond_exit_top1_ci_lo"]) * 100.0
            hi = float(r["cond_exit_top1_ci_hi"]) * 100.0
            ys.append(y); los.append(lo); his.append(hi)
            plot_rows.append({"panel": "A_cond_acc", "model": mname, "L": Lv, "val": y, "ci_lo": lo, "ci_hi": hi})
        if ys:
            ya = np.array(ys)
            ax.errorbar(Ls[:len(ys)], ya, yerr=[np.maximum(0, ya - np.array(los)), np.maximum(0, np.array(his) - ya)],
                        color=col, marker=mk, ls=ls, capsize=2.2, label=mname)
    ax.axhline(90.0, color=C_BLACK, ls="--", lw=0.9, alpha=0.6)
    ax.axhline(25.0, color=C_GRAY, ls=":", lw=0.9, alpha=0.6)
    ax.set_xticks(Ls)
    ax.set_xlabel("Extrapolated corridor length $L$")
    ax.set_ylabel("Conditional Exit Top-1 (%)")
    ax.set_title("A. Extrapolation Accuracy (Train $L\\in\\{1..4\\}$)")
    ax.legend(loc="center right", fontsize=6.6, frameon=True, framealpha=0.9)

    # Panel B: Context Coverage vs Unseen Context Rate (Sparse-Markov-9 / VOM(9))
    ax = axes[0, 1]
    mk9_bo = [next(r for r in bo_rows if r["model"] == "Sparse-Markov-9" and int(r["L"]) == Lv) for Lv in Ls]
    x = np.arange(len(Ls))
    w = 0.34
    cov = [float(r["full_context_coverage_mean"]) * 100.0 for r in mk9_bo]
    unseen = [float(r["unseen_context_rate_mean"]) * 100.0 for r in mk9_bo]
    ret = [float(r["frac_retaining_branch_mean"]) * 100.0 for r in mk9_bo]
    ax.bar(x - w, cov, width=w, color=C_BLUE, label="Full k-gram seen (%)")
    ax.bar(x, unseen, width=w, color=C_RED, label="Unseen k-gram (%)")
    ax.bar(x + w, ret, width=w, color=C_GREEN, label="Backoff retains entry (%)")
    ax.set_xticks(x); ax.set_xticklabels([f"$L={Lv}$" for Lv in Ls])
    ax.set_ylabel("Percentage of Test Contexts (%)")
    ax.set_title("B. Markov-9 / VOM(9) Context Coverage & Backoff")
    ax.set_ylim(0, 112)
    ax.legend(loc="center right", fontsize=6.8, frameon=True, framealpha=0.9)

    # Panel C: Effective Backoff Order & Total Exit Mass
    ax = axes[1, 0]
    eff_ord = [float(r["eff_backoff_order_mean"]) for r in mk9_bo]
    need_ord = [Lv + 1 for Lv in Ls]
    ax.plot(Ls, need_ord, color=C_BLACK, ls="--", marker="s", label="Order needed to see entry ($L+1$)")
    ax.plot(Ls, eff_ord, color=C_RED, ls="-", marker="o", label="Markov-9 effective backoff order")
    ax.fill_between(Ls, eff_ord, need_ord, color=C_RED, alpha=0.12, label="Entry stripped by suffix backoff")
    ax.set_xticks(Ls)
    ax.set_xlabel("Extrapolated corridor length $L$")
    ax.set_ylabel("Matched Context Order $m$")
    ax.set_title("C. Suffix Backoff Strips Leftmost Entry Token")
    ax.set_ylim(0, 10.5)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, framealpha=0.9)

    # Panel D: Odd-to-Even Interpolation Parity Mechanism (from odd_even_parity_audit.json)
    ax = axes[1, 1]
    par = json.loads((V2_RES / "odd_even_parity_audit.json").read_text())
    steps = [1, 2, 3, 4, 5, 6, 7]
    mi_by_l = {l: [] for l in steps}
    acc_by_l = {l: [] for l in steps}
    for rec in par:
        for st in rec["step_stats"]:
            lv = int(st["step_l"])
            if lv in mi_by_l:
                mi_by_l[lv].append(float(st["mi_bits"]))
                acc_by_l[lv].append(float(st["cond_acc_if_exit"]) * 100.0)
    mi_mean = [float(np.mean(mi_by_l[l])) for l in steps]
    acc_mean = [float(np.mean(acc_by_l[l])) for l in steps]
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l1 = ax.plot(steps, acc_mean, color=C_BLUE, marker="o", label="Cond. exit acc (%)")
    l2 = ax2.plot(steps, mi_mean, color=C_ORANGE, marker="^", ls="--", label="Branch MI $I(B; Z_l)$ (bits)")
    for l_even in (2, 4, 6):
        ax.axvspan(l_even - 0.35, l_even + 0.35, color=C_RED, alpha=0.09)
    ax.set_xticks(steps)
    ax.set_xlabel("Corridor step $l$ (shaded = unseen even test lengths)")
    ax.set_ylabel("Cond. Exit Acc (%)", color=C_BLUE)
    ax2.set_ylabel("Branch Mutual Info (bits)", color=C_ORANGE)
    ax.set_title("D. Odd-to-Even Interpolation Parity Collapse ($c=4$)")
    ax.set_ylim(0, 105)
    ax2.set_ylim(0, 2.2)
    lines = l1 + l2
    ax.legend(lines, [ln.get_label() for ln in lines], loc="lower left", fontsize=6.8, frameon=True)

    fig.tight_layout()
    save_fig_and_data(fig, "figD_extrapolation_mechanism", plot_rows)


def make_figE():
    """Figure E: First-Hitting Quality by Horizon H at L=4 (Metric B: Branch Exits ONLY),
    explicitly contrasting post_Bi (t=0, true Delta=5) vs post_S1 (t=1, Delta=4), midpoint (Delta=3), pre_exit (Delta=1).
    """
    rows = load_csv(V2_RES / "first_hitting_by_horizon.csv")
    Hs = [1, 2, 3, 4, 5, 6, 8, 16]
    positions = [
        ("post_Bi(t=0)", "Post-$B_i$ ($t=0$, true $\\Delta_Y=5$)", 5),
        ("post_S1(t=1)", "Post-$S_1$ ($t=1$, true $\\Delta_Y=4$)", 4),
        ("midpoint", "Midpoint $S_2$ ($t=2$, true $\\Delta_Y=3$)", 3),
        ("pre_exit(t=L)", "Pre-Exit $S_4$ ($t=4$, true $\\Delta_Y=1$)", 1),
    ]
    models = [
        ("Markov-1", C_RED, "x", "--"),
        ("Cloned-HMM(c=4)", C_ORANGE, "^", "-."),
        ("Cloned-HMM(c=6)", C_BLUE, "o", "-"),
        ("Analytical-Oracle", C_BLACK, "s", ":"),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(10.6, 2.9), sharey=True)
    plot_rows = []

    for ax, (plab, title, true_d) in zip(axes, positions):
        for mname, col, mk, ls in models:
            sub = [next(r for r in rows if int(r["L"]) == 4 and r["pos_label"] == plab
                        and r["metric_group"] == "MetricB_BranchExitsOnly" and r["model"] == mname and int(r["H"]) == h)
                   for h in Hs]
            y = np.array([float(r["cdf_brier_mean"]) for r in sub])
            lo = np.array([float(r["cdf_brier_ci_lo"]) for r in sub])
            hi = np.array([float(r["cdf_brier_ci_hi"]) for r in sub])
            ax.errorbar(Hs, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)],
                        color=col, marker=mk, ls=ls, capsize=2.0, label=mname)
            for h, yv, lv, hv in zip(Hs, y, lo, hi):
                plot_rows.append({"L": 4, "pos_label": plab, "true_delta_exit": true_d, "model": mname, "H": h,
                                  "metricB_brier": yv, "ci_lo": lv, "ci_hi": hv})
        ax.axvline(true_d, color=C_GREEN, ls="--", lw=1.1, alpha=0.85, label=f"True $\\Delta_Y={true_d}$" if plab == "post_Bi(t=0)" else None)
        ax.set_title(title, fontsize=8.4)
        ax.set_xlabel("Horizon $H$")
        ax.set_xticks([1, 2, 4, 6, 8, 16])
    axes[0].set_ylabel("Exit First-Hitting CDF Brier (Metric B)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=5, frameon=False)
    fig.tight_layout()
    save_fig_and_data(fig, "figE_first_hitting_horizon", plot_rows)


def make_figF():
    """Figure F: Cache Benefit Beyond Strong Baselines (Synthetic Equal-Slot Replay).
    Panel A: Single-stream hit rate vs K (L=4) across LRU, Markov-1, Sparse-Markov-(L+1), VOM(9), Cloned-HMM(c=6), Oracle-A, Belady-MIN.
    Panel B: Multi-workflow concurrency W in {1,4,8,16,32} at K/WS=0.50 (K=8) comparing aggregation rules.
    """
    sb_rows = load_csv(V2_RES / "replay_strong_baselines.csv")
    cc_rows = load_csv(V2_RES / "replay_concurrency.csv")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4))
    plot_rows = []

    # Panel A: Single-stream L=4 vs K
    ax = axes[0]
    Ks = [4, 6, 8, 10]
    pols_a = [
        ("LRU", C_GRAY, "x", ":"),
        ("Markov-1", C_RED, "v", "--"),
        ("Sparse-Markov-(L+1)", C_ORANGE, "s", "-."),
        ("VOM(max=9)", C_CYAN, "D", ":"),
        ("Cloned-HMM(c=6)", C_BLUE, "o", "-"),
        ("Oracle-A-Probabilistic", C_GREEN, "^", "--"),
        ("Oracle-B-Belady-MIN", C_BLACK, "*", "-"),
    ]
    for pname, col, mk, ls in pols_a:
        sub = [next(r for r in sb_rows if int(r["L"]) == 4 and int(r["K"]) == k and r["eviction_policy"] == pname) for k in Ks]
        y = np.array([float(r["request_hit_rate_mean"]) * 100.0 for r in sub])
        lo = np.array([float(r["request_hit_rate_ci_lo"]) * 100.0 for r in sub])
        hi = np.array([float(r["request_hit_rate_ci_hi"]) * 100.0 for r in sub])
        ax.errorbar(Ks, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)],
                    color=col, marker=mk, ls=ls, capsize=2.2, label=pname)
        for k, yv, lv, hv in zip(Ks, y, lo, hi):
            plot_rows.append({"panel": "A_single_L4", "x_K_or_W": k, "policy": pname, "hit_pct": yv, "ci_lo": lv, "ci_hi": hv})
    ax.set_xticks(Ks)
    ax.set_xlabel("Cache capacity $K$ (equal-size prefix slots, $|\\mathcal{A}|=16$)")
    ax.set_ylabel("Request Cache Hit Rate (%)")
    ax.set_title("A. Synthetic Single-Stream Replay ($L=4, W=1$)")
    ax.legend(loc="lower right", fontsize=6.6, frameon=True, framealpha=0.92)

    # Panel B: Concurrent W in {1,4,8,16,32} at K/WS = 0.50 (K=8)
    ax = axes[1]
    Ws = [1, 4, 8, 16, 32]
    pols_b = [
        ("LRU", C_GRAY, "x", ":"),
        ("Markov-1 + V(a)", C_RED, "v", "--"),
        ("Cloned-HMM(c=6) + Agg-A(MinDist)", C_ORANGE, "s", "-."),
        ("Cloned-HMM(c=6) + Agg-C(ProbAnyH)", C_PURPLE, "D", ":"),
        ("Cloned-HMM(c=6) + Agg-D(V(a))", C_BLUE, "o", "-"),
        ("Oracle-A + Agg-D(V(a))", C_GREEN, "^", "--"),
        ("Oracle-B-Belady-MIN", C_BLACK, "*", "-"),
    ]
    for pname, col, mk, ls in pols_b:
        sub = [next(r for r in cc_rows if int(r["W"]) == w and int(r["K"]) == 8 and r["policy"] == pname) for w in Ws]
        y = np.array([float(r["request_hit_rate_mean"]) * 100.0 for r in sub])
        lo = np.array([float(r["request_hit_rate_ci_lo"]) * 100.0 for r in sub])
        hi = np.array([float(r["request_hit_rate_ci_hi"]) * 100.0 for r in sub])
        ax.errorbar(Ws, y, yerr=[np.maximum(0, y - lo), np.maximum(0, hi - y)],
                    color=col, marker=mk, ls=ls, capsize=2.2, label=pname)
        for w, yv, lv, hv in zip(Ws, y, lo, hi):
            plot_rows.append({"panel": "B_concurrent_K8", "x_K_or_W": w, "policy": pname, "hit_pct": yv, "ci_lo": lv, "ci_hi": hv})
    ax.set_xscale("log", base=2)
    ax.set_xticks(Ws)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_xlabel("Concurrent active workflows $W$ (log$_2$ scale)")
    ax.set_ylabel("Request Cache Hit Rate (%)")
    ax.set_title("B. Synthetic Concurrent Replay ($L=4, K/\\mathrm{WS}=0.50$)")
    ax.legend(loc="lower right", fontsize=6.4, frameon=True, framealpha=0.92)

    fig.tight_layout()
    save_fig_and_data(fig, "figF_cache_strong_baselines", plot_rows)


def main():
    make_figA()
    make_figB()
    make_figC()
    make_figD()
    make_figE()
    make_figF()
    print("[plot_audit_figures DONE] Generated figA..figF (PDF + 300-DPI PNG + CSV plot_data).")


if __name__ == "__main__":
    main()
