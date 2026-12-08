"""Plot each pair's ratios from its recorded run-level medians."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).parent
cases = [
    ("512 tokens\ntemplate lookahead", "template-comparison.json", "hmm"),
    ("4096 tokens\nrole lookahead", "long-comparison.json", "hmm"),
    ("512 tokens\nshared executor", "shared-executor/comparison.json", "hmm"),
    ("512 tokens\nboth with graph", "same-graph-comparison.json", "hmm-graph"),
]
metrics = [("Throughput", "req_s", False), ("P95 time to first token", "step_ttft_p95_ms", True),
           ("P95 end-to-end latency", "step_p95_ms", True)]
fig, axes = plt.subplots(1, 3, figsize=(10, 3.9), sharey=True, layout="constrained")
for ax, (title, metric, invert) in zip(axes, metrics):
    values = []
    for label, filename, arm in cases:
        record = json.loads((root / filename).read_text())
        assert record["equal_requests_outputs_finish_reasons_and_budgets"]
        runs = record["median_of_run_metrics"]
        ratio = runs[arm][metric] / runs["kvflow"][metric]
        values.append(1 / ratio if invert else ratio)
    ax.barh(range(len(cases)), [v - 1 for v in values], left=1, color="#257d73", height=.52)
    ax.axvline(1, color="#36454f", lw=1)
    ax.set_xlim(.97, 1.66)
    ax.set_title(title, fontsize=11)
    ax.grid(axis="x", alpha=.17)
    ax.set_axisbelow(True)
    for i, value in enumerate(values):
        ax.text(value + .006, i, f"{value:.2f}×", va="center", fontsize=9)
axes[0].set_yticks(range(len(cases)), [x[0] for x in cases])
axes[0].invert_yaxis()
fig.suptitle("KVFlow with active HMM cache management on RTX 4090", fontsize=14)
fig.supxlabel("Speedup over the paired KVFlow baseline (1.0×). Latency includes graph updates.", fontsize=10)
fig.savefig(root / "serving-comparison.png", dpi=160)
