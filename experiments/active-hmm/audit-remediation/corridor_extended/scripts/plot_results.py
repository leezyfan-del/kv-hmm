#!/usr/bin/env python3
"""Generate all 8 ICML/NeurIPS publication-grade figures (PDF + 300-DPI PNG + CSV data).

Style: white background, colorblind-friendly Okabe-Ito palette, clean spines,
explicit 95% bootstrap confidence intervals, readable dual-column typography.
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
EXT_ROOT = SCRIPTS_DIR.parent
RES_DIR = EXT_ROOT / "results"
FIG_DIR = EXT_ROOT / "figures"
FIG_DATA_DIR = FIG_DIR / "plot_data"

# Okabe-Ito colorblind-safe palette
OI = {
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "sky": "#56B4E9",
    "black": "#111111",
    "gray": "#666666",
}

plt.rcParams.update({
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.edgecolor": "#333333",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": "#dddddd",
    "grid.linestyle": "--",
    "grid.linewidth": 0.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def load_csv(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def save_fig(fig, stem: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  [Saved] {stem}.pdf / .png")


def dump_plot_csv(stem: str, rows: list[dict]):
    FIG_DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with (FIG_DATA_DIR / f"{stem}_data.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


# -----------------------------------------------------------------------------
# Fig 1: L x k Markov Order Heatmap (Accuracy & Brier)
# -----------------------------------------------------------------------------
def plot_fig1():
    rows = load_csv(RES_DIR / "exp1_summary.csv")
    sub = [r for r in rows if r["protocol"] == "B" and int(r["n_train"]) == 600]
    Ls = [1, 2, 3, 4, 6, 8]
    ks = list(range(1, 10))
    acc_mat = np.zeros((len(Ls), len(ks)))
    bs_mat = np.zeros((len(Ls), len(ks)))
    lk = {(int(r["L"]), r["model"]): r for r in sub}
    export = []
    for i, L in enumerate(Ls):
        for j, k in enumerate(ks):
            r = lk[(L, f"Markov-{k}")]
            acc_mat[i, j] = float(r["pop_exit_top1_mean"]) * 100.0
            bs_mat[i, j] = float(r["pop_exit_brier_mean"])
            export.append({"L": L, "k": k, "pop_exit_top1_pct": acc_mat[i, j], "pop_exit_brier": bs_mat[i, j]})
    dump_plot_csv("fig1_markov_order_heatmap", export)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    im0 = axes[0].imshow(acc_mat, cmap="viridis", vmin=20, vmax=95, aspect="auto")
    axes[0].set_title("(a) Population Exit Top-1 Accuracy (%)")
    axes[0].set_xticks(range(len(ks)))
    axes[0].set_xticklabels([f"k={k}" for k in ks])
    axes[0].set_yticks(range(len(Ls)))
    axes[0].set_yticklabels([f"L={L}" for L in Ls])
    axes[0].set_xlabel("Markov Order $k$")
    axes[0].set_ylabel("Corridor Length $L$")
    axes[0].grid(False)
    for i in range(len(Ls)):
        for j in range(len(ks)):
            v = acc_mat[i, j]
            axes[0].text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7.5,
                         color="white" if v < 55 else "black", fontweight="bold" if v > 80 else "normal")

    im1 = axes[1].imshow(bs_mat, cmap="viridis_r", vmin=0.18, vmax=0.78, aspect="auto")
    axes[1].set_title("(b) Population Exit Multiclass Brier ($\\downarrow$)")
    axes[1].set_xticks(range(len(ks)))
    axes[1].set_xticklabels([f"k={k}" for k in ks])
    axes[1].set_xlabel("Markov Order $k$")
    axes[1].grid(False)
    for i in range(len(Ls)):
        for j in range(len(ks)):
            v = bs_mat[i, j]
            axes[1].text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.0,
                         color="white" if v > 0.5 else "black")

    fig.colorbar(im0, ax=axes[0], fraction=0.046, pad=0.03)
    fig.colorbar(im1, ax=axes[1], fraction=0.046, pad=0.03)
    fig.tight_layout()
    save_fig(fig, "fig1_markov_order_heatmap")


# -----------------------------------------------------------------------------
# Fig 2: Accuracy & Brier vs Corridor Length L (N_train=60 & 600)
# -----------------------------------------------------------------------------
def plot_fig2():
    rows = load_csv(RES_DIR / "exp1_summary.csv")
    Ls = [1, 2, 3, 4, 6, 8]
    series = [
        ("Markov-1", "Markov-1", OI["gray"], ":", "o"),
        ("Markov-2", "Markov-2", OI["orange"], "--", "s"),
        ("Markov-3", "Markov-3", OI["sky"], "--", "^"),
        ("VOM(max=9)", "VOM / Oracle-Markov", OI["green"], "-.", "D"),
        ("Cloned-HMM(c=4,R=1)", "Cloned HMM ($c=4, R=1$)", OI["purple"], "-", "v"),
        ("Cloned-HMM(c=4,R=10)", "Cloned HMM ($c=4, R=10$)", OI["blue"], "-", "o"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
    export = []
    for ax, nt, title in [(axes[0], 60, "(a) Low Data ($N_{\\mathrm{train}}=60$)"), (axes[1], 600, "(b) Moderate Data ($N_{\\mathrm{train}}=600$)")]:
        lk = {(int(r["L"]), r["model"]): r for r in rows if r["protocol"] == "B" and int(r["n_train"]) == nt}
        ax.axhline(90.0, color=OI["black"], linestyle=":", linewidth=0.8, label="Bayes Optimal (90%)")
        ax.axhline(25.0, color=OI["vermillion"], linestyle=":", linewidth=0.8, label="Memoryless Floor (25%)")
        for mkey, lbl, col, ls, mk in series:
            ys = [float(lk[(L, mkey)]["pop_exit_top1_mean"]) * 100.0 for L in Ls]
            lo = [float(lk[(L, mkey)]["pop_exit_top1_ci_lo"]) * 100.0 for L in Ls]
            hi = [float(lk[(L, mkey)]["pop_exit_top1_ci_hi"]) * 100.0 for L in Ls]
            ax.plot(Ls, ys, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=lbl)
            ax.fill_between(Ls, lo, hi, color=col, alpha=0.14, linewidth=0)
            for L, y, l, h in zip(Ls, ys, lo, hi):
                export.append({"n_train": nt, "L": L, "model": mkey, "mean_pct": y, "ci_lo": l, "ci_hi": h})
        ax.set_title(title)
        ax.set_xlabel("Corridor Length $L$")
        ax.set_xticks(Ls)
        ax.set_ylim(18, 98)
    axes[0].set_ylabel("Population Exit Top-1 Acc (%)")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.18), frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig2_accuracy_vs_corridor_length")
    dump_plot_csv("fig2_accuracy_vs_corridor_length", export)


# -----------------------------------------------------------------------------
# Fig 3: Clone Count vs Theoretical Brier Lower Bound + Branch Rank Bound
# -----------------------------------------------------------------------------
def plot_fig3():
    brier_rows = load_csv(RES_DIR / "theory_brier_curves.csv")
    branch_rows = load_csv(RES_DIR / "exp2_branch_summary.csv")
    dump_plot_csv("fig3_clone_count_brier_theory", brier_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
    # Panel (a): 3-curve Brier theory vs construction vs EM
    cs = [int(r["c"]) for r in brier_rows]
    th = [float(r["theory_brier_bound"]) for r in brier_rows]
    ex = [float(r["explicit_construction_brier"]) for r in brier_rows]
    e60 = [float(r["em_N60_brier_mean"]) for r in brier_rows]
    e60_lo = [float(r["em_N60_brier_ci_lo"]) for r in brier_rows]
    e60_hi = [float(r["em_N60_brier_ci_hi"]) for r in brier_rows]
    e600 = [float(r["em_N600_brier_mean"]) for r in brier_rows]
    e600_lo = [float(r["em_N600_brier_ci_lo"]) for r in brier_rows]
    e600_hi = [float(r["em_N600_brier_ci_hi"]) for r in brier_rows]
    e5000 = [float(r["em_N5000_brier_mean"]) for r in brier_rows]
    e5000_lo = [float(r["em_N5000_brier_ci_lo"]) for r in brier_rows]
    e5000_hi = [float(r["em_N5000_brier_ci_hi"]) for r in brier_rows]

    ax = axes[0]
    ax.plot(cs, th, color=OI["black"], linewidth=2.0, linestyle="-", marker="o", markersize=5, label="Theory Lower Bound (Prop. 3)")
    ax.plot(cs, ex, color=OI["green"], linewidth=1.4, linestyle=":", marker="x", markersize=6, label="Explicit Construction")
    ax.plot(cs, e5000, color=OI["blue"], linewidth=1.5, marker="s", markersize=4.5, label="Learned EM ($N=5000$)")
    ax.fill_between(cs, e5000_lo, e5000_hi, color=OI["blue"], alpha=0.14)
    ax.plot(cs, e600, color=OI["orange"], linewidth=1.5, marker="^", markersize=4.5, label="Learned EM ($N=600$)")
    ax.fill_between(cs, e600_lo, e600_hi, color=OI["orange"], alpha=0.14)
    ax.plot(cs, e60, color=OI["vermillion"], linewidth=1.4, linestyle="--", marker="v", markersize=4.5, label="Learned EM ($N=60$)")
    ax.fill_between(cs, e60_lo, e60_hi, color=OI["vermillion"], alpha=0.12)
    ax.axvline(4, color=OI["gray"], linestyle="--", linewidth=0.9)
    ax.set_title("(a) Brier Bound vs. Clone Count ($B=4, L=4$)")
    ax.set_xlabel("Clones per Role $c$")
    ax.set_ylabel("Population Exit Brier ($\\downarrow$)")
    ax.set_xticks(cs)
    ax.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.2)

    # Panel (b): Branch ablation (L=2, N_train=600) showing knee at c = B
    ax2 = axes[1]
    colors_b = {2: OI["sky"], 3: OI["green"], 4: OI["blue"], 6: OI["orange"], 8: OI["vermillion"]}
    for B in (2, 3, 4, 6, 8):
        sub = sorted([r for r in branch_rows if int(r["B"]) == B and int(r["L"]) == 2], key=lambda x: int(x["c"]))
        xs = [int(r["c"]) for r in sub]
        ys = [float(r["pop_exit_brier_mean"]) for r in sub]
        lo = [float(r["pop_exit_brier_ci_lo"]) for r in sub]
        hi = [float(r["pop_exit_brier_ci_hi"]) for r in sub]
        ax2.plot(xs, ys, color=colors_b[B], marker="o", markersize=4.2, linewidth=1.5, label=f"$B={B}$ (knee $c={B}$)")
        ax2.fill_between(xs, lo, hi, color=colors_b[B], alpha=0.12)
    ax2.set_title("(b) Rank Bound Across Branch Counts ($L=2$)")
    ax2.set_xlabel("Clones per Role $c$")
    ax2.set_ylabel("Population Exit Brier ($\\downarrow$)")
    ax2.legend(loc="upper right", frameon=True, framealpha=0.9, fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig3_clone_count_brier_theory")


# -----------------------------------------------------------------------------
# Fig 4: EM Initialization, Restart Scaling, Equal-Budget & Convergence
# -----------------------------------------------------------------------------
def plot_fig4():
    r_rows = load_csv(RES_DIR / "exp3_restarts_summary.csv")
    b_rows = load_csv(RES_DIR / "exp3_budget_summary.csv")
    curves = json.loads((RES_DIR / "exp3_ll_curves.json").read_text())
    dump_plot_csv("fig4_em_restart_stability", [r for r in r_rows if int(r["L"]) == 4])

    fig, axes = plt.subplots(1, 3, figsize=(8.8, 2.8))
    # Panel (a): 7 init modes vs R at L=4, N_train=600
    inits = [
        ("predecessor_det", "A: Pred-Det", OI["black"], ":", "x"),
        ("symmetric", "B: Symmetric", OI["gray"], ":", "+"),
        ("uniform_rand", "C: Uniform", OI["sky"], "--", "^"),
        ("dirichlet_1.0", "D: Dir(1.0)", OI["blue"], "-", "o"),
        ("dirichlet_0.1", "E: Dir(0.1)", OI["green"], "-", "s"),
        ("dirichlet_0.01", "F: Dir(0.01)", OI["orange"], "-", "D"),
        ("predecessor_jitter", "G: Pred+Jitter", OI["purple"], "-.", "v"),
    ]
    Rs = [1, 3, 5, 10, 20]
    ax = axes[0]
    for im, lbl, col, ls, mk in inits:
        sub = {int(r["R"]): r for r in r_rows if int(r["L"]) == 4 and int(r["n_train"]) == 600 and r["init_mode"] == im and r["selection"] == "train_ll"}
        ys = [float(sub[R]["pop_exit_top1_mean"]) * 100.0 for R in Rs]
        lo = [float(sub[R]["pop_exit_top1_ci_lo"]) * 100.0 for R in Rs]
        hi = [float(sub[R]["pop_exit_top1_ci_hi"]) * 100.0 for R in Rs]
        ax.plot(Rs, ys, color=col, linestyle=ls, marker=mk, markersize=4, linewidth=1.4, label=lbl)
        ax.fill_between(Rs, lo, hi, color=col, alpha=0.10)
    ax.axhline(90.0, color=OI["black"], linestyle=":", linewidth=0.7)
    ax.set_title("(a) Init & Restarts ($L=4, N=600$)")
    ax.set_xlabel("Random Restarts $R$")
    ax.set_ylabel("Pop. Exit Top-1 (%)")
    ax.set_xticks(Rs)
    ax.set_ylim(20, 96)
    ax.legend(loc="lower right", fontsize=6.6, ncol=2, frameon=True, framealpha=0.88)

    # Panel (b): Equal-iteration budget comparison (1x150, 1x1500, 10x150, 5x300, 3x500)
    ax2 = axes[1]
    bud_order = ["1x150", "1x1500", "3x500", "5x300", "10x150"]
    x = np.arange(len(bud_order))
    w = 0.36
    for idx_nt, (nt, col, lbl) in enumerate([(60, OI["orange"], "$N=60$"), (600, OI["blue"], "$N=600$")]):
        lk = {r["budget"]: r for r in b_rows if int(r["L"]) == 4 and int(r["n_train"]) == nt}
        ys = [float(lk[b]["pop_exit_top1_mean"]) * 100.0 for b in bud_order]
        yerr = [
            [y - float(lk[b]["pop_exit_top1_ci_lo"]) * 100.0 for y, b in zip(ys, bud_order)],
            [float(lk[b]["pop_exit_top1_ci_hi"]) * 100.0 - y for y, b in zip(ys, bud_order)],
        ]
        ax2.bar(x + (idx_nt - 0.5) * w, ys, width=w, color=col, alpha=0.85, yerr=yerr, capsize=2.5, label=lbl)
    ax2.axhline(90.0, color=OI["black"], linestyle=":", linewidth=0.8)
    ax2.set_title("(b) Equal-Iteration Budget ($L=4$)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(bud_order, rotation=20, ha="right")
    ax2.set_ylabel("Pop. Exit Top-1 (%)")
    ax2.set_ylim(20, 98)
    ax2.legend(loc="lower right", fontsize=7.5)

    # Panel (c): EM Log-Likelihood Convergence Curves (seed 0, L=4, N=600)
    ax3 = axes[2]
    for key, lbl, col in [
        ("predecessor_det_N600", "Pred-Det (stuck)", OI["black"]),
        ("dirichlet_1.0_N600", "Dir(1.0) restarts", OI["blue"]),
        ("dirichlet_0.1_N600", "Dir(0.1) restarts", OI["green"]),
    ]:
        seqs = curves.get(key, [])
        for idx_s, seq in enumerate(seqs[:3]):
            ax3.plot(range(1, len(seq) + 1), seq, color=col, alpha=0.75 if idx_s == 0 else 0.4,
                     linewidth=1.4 if idx_s == 0 else 0.9, label=lbl if idx_s == 0 else None)
    ax3.set_title("(c) EM Log-Likelihood Curves")
    ax3.set_xlabel("EM Iteration")
    ax3.set_ylabel("Train Log-Likelihood")
    ax3.legend(loc="lower right", fontsize=7.0)

    fig.tight_layout()
    save_fig(fig, "fig4_em_restart_stability")


# -----------------------------------------------------------------------------
# Fig 5: Information Retention I(B; Z_l) Along Corridor + Aligned Heatmaps
# -----------------------------------------------------------------------------
def plot_fig5():
    mi_rows = load_csv(RES_DIR / "theory_mi_corridor.csv")
    th_json = json.loads((RES_DIR / "theory_verification.json").read_text())
    dump_plot_csv("fig5_information_retention", mi_rows)

    fig = plt.figure(figsize=(7.8, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.8, 1.0, 1.0], wspace=0.35)
    ax0 = fig.add_subplot(gs[0, 0])
    configs = [
        ("c=1, R=10", "c=1 (bound 0)", OI["gray"], ":"),
        ("c=2, R=10", "c=2 (max 1 bit)", OI["orange"], "--"),
        ("c=3, R=10", "c=3 (max 1.5 bit)", OI["sky"], "--"),
        ("c=4, Pred-Det (N=600)", "c=4 Pred-Det", OI["vermillion"], ":"),
        ("c=4, R=1 (N=600)", "c=4 Dir(1.0) R=1", OI["purple"], "-."),
        ("c=4, R=10 (N=600)", "c=4 Dir(1.0) R=10", OI["blue"], "-"),
        ("c=8, R=10 (N=600)", "c=8 Dir(1.0) R=10", OI["green"], "-"),
    ]
    for cfg, lbl, col, ls in configs:
        sub = sorted([r for r in mi_rows if r["config"] == cfg], key=lambda x: int(x["position"]))
        xs = [int(r["position"]) for r in sub]
        ys = [float(r["mi_mean"]) for r in sub]
        lo = [float(r["mi_ci_lo"]) for r in sub]
        hi = [float(r["mi_ci_hi"]) for r in sub]
        ax0.plot(xs, ys, color=col, linestyle=ls, marker="o", markersize=3.5, linewidth=1.4, label=lbl)
        ax0.fill_between(xs, lo, hi, color=col, alpha=0.12)
    ax0.axhline(2.0, color=OI["black"], linestyle=":", linewidth=0.8)
    ax0.set_title("(a) Mutual Info $I(B; Z_l)$ ($L=8$)")
    ax0.set_xlabel("Corridor Position $l$")
    ax0.set_ylabel("$I(B; Z_l)$ (bits)")
    ax0.set_xticks(range(1, 9))
    ax0.set_ylim(-0.05, 2.15)
    ax0.legend(loc="lower left", fontsize=6.5, frameon=True, framealpha=0.88)

    # Panel (b) & (c): Aligned clone posteriors at exit l=8 (Pred-Det vs c=4 R=10)
    heats = th_json["prop4_representative_aligned_heatmaps"]
    for ax, key, title in [
        (fig.add_subplot(gs[0, 1]), "c=4, Pred-Det (N=600)", "(b) Pred-Det ($l=8$)"),
        (fig.add_subplot(gs[0, 2]), "c=4, R=10 (N=600)", "(c) Dir(1.0) $R=10$ ($l=8$)"),
    ]:
        mat = np.array(heats[key]["l8"], dtype=np.float64)
        im = ax.imshow(mat, cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_title(title)
        ax.set_xlabel("Aligned Clone $k$")
        ax.set_ylabel("Entry Branch $B$")
        ax.set_xticks(range(mat.shape[1]))
        ax.set_xticklabels([f"c{k+1}" for k in range(mat.shape[1])])
        ax.set_yticks(range(4))
        ax.set_yticklabels(["M", "V", "C", "A"])
        ax.grid(False)
        for i in range(4):
            for j in range(mat.shape[1]):
                v = mat[i, j]
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7.0,
                        color="white" if v > 0.55 else "black")

    fig.tight_layout()
    save_fig(fig, "fig5_information_retention")


# -----------------------------------------------------------------------------
# Fig 6: Mixed-Length Generalization (repeated_tool vs distinct_tools)
# -----------------------------------------------------------------------------
def plot_fig6():
    rows = load_csv(RES_DIR / "exp4_mixed_summary.csv")
    dump_plot_csv("fig6_mixed_length_generalization", rows)
    settings = [
        ("A_mixed_iid", "all", "A: Mixed\nIID"),
        ("B_interpolation", "all", "B: Interp.\n(2,4,6)"),
        ("C_extrapolation", "all", "C: Extrap.\n(5,6,8)"),
        ("D_long_tailed", "rare_long_L6_8", "D: Long-Tail\n(L=6,8)"),
    ]
    models = [
        ("Markov-2", "Markov-2", OI["orange"]),
        ("Markov-5", "Markov-5", OI["sky"]),
        ("VOM(max=9)", "VOM(9)", OI["green"]),
        ("Last-NonShared-Rule", "Last-NonShared", OI["gray"]),
        ("Cloned-HMM(c=4)", "Cloned HMM (c=4)", OI["blue"]),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, topo, title in [
        (axes[0], "repeated_tool", "(a) Repeated SharedTool (Zero OOV)"),
        (axes[1], "distinct_tools", "(b) Distinct SharedTool_1..L (OOV in C)"),
    ]:
        lk = {(r["setting"], r["slice"], r["model"]): r for r in rows if r["topology"] == topo}
        x = np.arange(len(settings))
        w = 0.15
        for mi, (mkey, lbl, col) in enumerate(models):
            ys = [float(lk[(st, sl, mkey)]["cond_exit_top1_mean"]) * 100.0 for st, sl, _ in settings]
            lo = [float(lk[(st, sl, mkey)]["cond_exit_top1_ci_lo"]) * 100.0 for st, sl, _ in settings]
            hi = [float(lk[(st, sl, mkey)]["cond_exit_top1_ci_hi"]) * 100.0 for st, sl, _ in settings]
            yerr = [[y - l for y, l in zip(ys, lo)], [h - y for y, h in zip(ys, hi)]]
            ax.bar(x + (mi - 2) * w, ys, width=w, color=col, alpha=0.88, yerr=yerr, capsize=2, label=lbl)
        ax.axhline(90.0, color=OI["black"], linestyle=":", linewidth=0.8)
        ax.axhline(25.0, color=OI["vermillion"], linestyle=":", linewidth=0.8)
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels([s[2] for s in settings])
        ax.set_ylim(0, 102)
    axes[0].set_ylabel("Conditional Exit Top-1 (%)")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.14), frameon=False)
    fig.tight_layout()
    save_fig(fig, "fig6_mixed_length_generalization")


# -----------------------------------------------------------------------------
# Fig 7: Real Memory Footprint & Online Inference Latency Tradeoff
# -----------------------------------------------------------------------------
def plot_fig7():
    rows = load_csv(RES_DIR / "runtime_benchmark.csv")
    dump_plot_csv("fig7_memory_latency_tradeoff", rows)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))

    for ax, setting, title in [
        (axes[0], "ProtocolB_4branch", "(a) 4-Branch Corridor ($L=4, |A|=16$)"),
        (axes[1], "MultiTenant_12x4", "(b) Multi-Tenant ($12\\times 4, L=4, |A|=192$)"),
    ]:
        sub = [r for r in rows if r["setting"] == setting and int(r["L"]) == 4]
        names = [r["model"].replace(" (Oracle)", "*") for r in sub]
        mem_kb = [(float(r["python_container_bytes"]) + float(r["numpy_buffer_bytes"])) / 1024.0 for r in sub]
        pred_p50 = [float(r["pred_p50_us"]) for r in sub]
        upd_p50 = [float(r["update_p50_us"]) for r in sub]

        x = np.arange(len(names))
        w = 0.36
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        b1 = ax.bar(x - w / 2, mem_kb, width=w, color=OI["blue"], alpha=0.82, label="Memory (KB)")
        b2 = ax2.bar(x + w / 2, [u + p for u, p in zip(upd_p50, pred_p50)], width=w, color=OI["orange"], alpha=0.82, label="Update+Pred p50 ($\\mu$s)")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(names, rotation=25, ha="right", fontsize=7.5)
        ax.set_ylabel("Actual Memory (KB)", color=OI["blue"])
        ax2.set_ylabel("Online Latency p50 ($\\mu$s)", color=OI["orange"])
        ax.set_yscale("log")
        ax2.grid(False)
        if setting == "ProtocolB_4branch":
            ax.legend(handles=[b1, b2], loc="upper left", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig7_memory_latency_tradeoff")


# -----------------------------------------------------------------------------
# Fig 8: Multi-Step First-Hitting Quality & Synthetic KV Replay
# -----------------------------------------------------------------------------
def plot_fig8():
    fh_rows = load_csv(RES_DIR / "first_hitting_summary.csv")
    rep_rows = load_csv(RES_DIR / "synthetic_replay_summary.csv")
    dump_plot_csv("fig8_first_hitting_quality", fh_rows)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 2.9))
    # Panel (a): CDF Brier across H at L=4 from midpoint
    Hs = [1, 2, 4, 8, 16]
    ax = axes[0]
    for mkey, lbl, col, ls, mk in [
        ("Markov-1", "Markov-1", OI["gray"], ":", "o"),
        ("Markov-2", "Markov-2", OI["orange"], "--", "s"),
        ("Oracle-Markov(L+1)", "Oracle-Markov(5)", OI["green"], "-.", "D"),
        ("Cloned-HMM(c=4)", "Cloned HMM ($c=4$)", OI["blue"], "-", "^"),
    ]:
        sub = {int(r["H"]): r for r in fh_rows if int(r["L"]) == 4 and r["start_pos"] == "midpoint" and r["model"] == mkey}
        ys = [float(sub[H]["cdf_brier_mean"]) for H in Hs]
        lo = [float(sub[H]["cdf_brier_ci_lo"]) for H in Hs]
        hi = [float(sub[H]["cdf_brier_ci_hi"]) for H in Hs]
        ax.plot(Hs, ys, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=lbl)
        ax.fill_between(Hs, lo, hi, color=col, alpha=0.14)
    ax.set_title("(a) First-Hitting CDF Brier ($L=4$, Midpoint)")
    ax.set_xlabel("Lookahead Horizon $H$")
    ax.set_ylabel("CDF Brier Score ($\\downarrow$)")
    ax.set_xscale("log", base=2)
    ax.set_xticks(Hs)
    ax.set_xticklabels([str(H) for H in Hs])
    ax.legend(loc="upper left", fontsize=7.2)

    # Panel (b): Synthetic KV-Cache Replay Hit Rate vs K (L=4)
    ax2 = axes[1]
    Ks = [4, 6, 8, 10]
    for pkey, lbl, col, ls, mk in [
        ("LRU", "LRU", OI["gray"], ":", "o"),
        ("Markov-1", "Markov-1 Evict", OI["vermillion"], "--", "v"),
        ("Markov-2", "Markov-2 Evict", OI["orange"], "--", "s"),
        ("Cloned-HMM(c=4)", "Cloned HMM Evict", OI["blue"], "-", "^"),
        ("Belady-MIN", "Belady MIN (Oracle)", OI["black"], "-.", "D"),
    ]:
        sub = {int(r["cache_K"]): r for r in rep_rows if int(r["L"]) == 4 and r["policy"] == pkey}
        ys = [float(sub[K]["hit_rate_mean"]) * 100.0 for K in Ks]
        ax2.plot(Ks, ys, color=col, linestyle=ls, marker=mk, markersize=4.5, linewidth=1.6, label=lbl)
    ax2.set_title("(b) Synthetic KV Replay Hit Rate ($L=4$)")
    ax2.set_xlabel("Equal-Size Cache Capacity $K$")
    ax2.set_ylabel("Prefix Hit Rate (%)")
    ax2.set_xticks(Ks)
    ax2.legend(loc="lower right", fontsize=7.2)

    fig.tight_layout()
    save_fig(fig, "fig8_first_hitting_quality")


def main():
    plot_fig1()
    plot_fig2()
    plot_fig3()
    plot_fig4()
    plot_fig5()
    plot_fig6()
    plot_fig7()
    plot_fig8()
    print("[All 8 figures generated successfully!]")


if __name__ == "__main__":
    main()
