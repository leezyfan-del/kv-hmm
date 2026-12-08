"""Plot measured token lengths from the matched PEER requests."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

here = Path(__file__).resolve().parent
def plot(input_path, output_path):
    data = json.loads(input_path.read_text())
    fig, ax = plt.subplots(figsize=(7.2, 3.8), layout="constrained")
    bins = np.arange(0, max(data["summary"][k]["max"] for k in ("fixed", "dynamic", "output"))+11, 10)
    for label, color in (("fixed", "#13756a"), ("dynamic", "#85448c"), ("output", "#bd5723")):
        counts = [row[label] for row in data["rows"]]
        ax.hist(counts, bins=bins, density=True, histtype="step", lw=2.0, color=color, label=label.capitalize())
    ax.set(xlabel="Token count", ylabel="Density (per token)", title="PEER Financial QA · local four-role workflow")
    ax.legend(frameon=False)
    ax.text(.99,.88,data.get("plot_note", "18 held-out questions · 72 requests\n64-token output limit"),transform=ax.transAxes,
            ha="right", va="top", fontsize=9)
    ax.grid(axis="y", alpha=.17)
    fig.savefig(output_path,dpi=150)
    plt.close(fig)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=here/"lengths.json")
    parser.add_argument("--output", type=Path, default=here/"lengths.png")
    args = parser.parse_args()
    plot(args.input, args.output)
