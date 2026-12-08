"""Visualize strict equal-output ratios from the Figure 4-shaped delivery runs."""
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent


def equal_output_ratio(row, numerator):
    key = "hmm/graph" if numerator == "graph" else f"{numerator}/hmm"
    pair = row["pairs"].get(key)
    if pair and pair["identical"] == row["requests"]:
        return row["arms"][numerator]["seconds"] / row["arms"]["hmm"]["seconds"]
    return None


def main():
    data = json.loads((HERE / "unified-results.json").read_text())
    labels = []
    ratios = {key: [] for key in ("kvflow", "gpu", "graph")}
    for profile, row in data.items():
        _, fixed, dynamic, branches = profile.split("-")
        labels.append(f"{fixed} / {dynamic} / {dynamic}  ·  {branches.upper()}")
        for key, values in ratios.items():
            values.append(equal_output_ratio(row, key))

    fig, (total, cache) = plt.subplots(1, 2, sharey=True, figsize=(10.4, 5.8),
                                        gridspec_kw={"width_ratios": [1.55, 1]})
    fig.subplots_adjust(left=.205, right=.97, bottom=.17, top=.79, wspace=.12)
    total.set_xscale("log", base=2)
    largest = max((v for key in ("kvflow", "gpu") for v in ratios[key] if v), default=1)
    limit = max(16, 2 ** math.ceil(math.log2(largest)))
    ticks = [2 ** k for k in range(int(math.log2(limit))+1)]
    total.set_xlim(.85, limit * 1.12)
    total.set_xticks(ticks, [f"{x:g}×" for x in ticks])
    total.axvline(10, color="#697a8e", ls="--", lw=1)
    total.text(10, 1.015, "10× target", transform=total.get_xaxis_transform(),
               ha="center", color="#49596c", fontsize=8)
    for key, offset, marker, color, label in (("kvflow", -.11, "o", "#155d87", "vs original KVFlow"),
                                               ("gpu", .11, "s", "#ba6927", "vs GPU-only SGLang")):
        values = [(v, i+offset) for i, v in enumerate(ratios[key]) if v is not None]
        total.scatter([a for a,_ in values], [b for _,b in values], s=40,
                      color=color, marker=marker, label=label, zorder=3)
    cache_ratios = [v for v in ratios["graph"] if v is not None]
    for i, value in enumerate(ratios["graph"]):
        if value is not None:
            cache.plot(value, i, marker="o", color="#257454", ms=6)
            cache.annotate(f"{value:.2f}×", (value, i), xytext=(5, 0),
                           textcoords="offset points", va="center", fontsize=8)
    cache.set_xlim(min([.90]+cache_ratios)-.015, max([1.1]+cache_ratios)+.12)
    total.set_yticks(range(len(labels)), labels)
    total.set_ylim(len(labels)-.5, -.5)
    total.set_title("Full system speedup", loc="left", fontsize=12)
    cache.set_title("Graph time / HMM time with the same decoder", loc="left", fontsize=9)
    for ax in (total, cache):
        ax.axvline(1, color="#88939b", lw=1)
        ax.grid(axis="y", color="#e0e5e8", lw=.7)
        ax.set_axisbelow(True)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=8)
    fig.text(.035, .94, "KVFlow workflow completion time", fontsize=17, weight="bold")
    fig.text(.035, .885, "RTX 4090 · Llama-3.1-8B BF16 · 100 requests per profile · same frozen inputs", fontsize=10)
    total.legend(loc="upper center", bbox_to_anchor=(.44,-.11), ncol=2, frameon=False, fontsize=9)
    fig.text(.035, .023, "Rows show fixed / dynamic / output tokens and branch count. A missing point means no complete, equal-output pair.", fontsize=9)
    fig.savefig(HERE / "unified-speedups.png", dpi=170, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
