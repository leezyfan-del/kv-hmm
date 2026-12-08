"""Plot complete local Figure 4 series with the GPU-only denominator."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("report", type=Path)
parser.add_argument("out",type=Path)
args = parser.parse_args()
raw = json.loads(args.report.read_text())
profiles = [(k,v) for k,v in raw.items() if {"gpu","kvflow","hmm"} <= set(v["arms"])]
if not profiles:
    parser.error("No complete three-arm comparisons")
models = {Path(x["effective_settings"]["model_path"]).name for _, x in profiles}
if len(models) != 1:
    parser.error("Separate the plots by model")
fig, ax = plt.subplots(figsize=(7.5,4.0), layout="constrained")
loc = np.arange(len(profiles))
for i,(arm,label,color) in enumerate((("gpu","SGLang GPU-only","#727782"),("kvflow","KVFlow","#5278a9"),("hmm","KVFlow + HMM","#178475"))):
    vals = [row["arms"][arm]["speedup_over_gpu"] for _,row in profiles]
    bars = ax.bar(loc+(i-1)*.24, vals, width=.22, color=color,label=label)
    for bar,value,(_,row) in zip(bars,vals,profiles):
        # An asterisk preserves the distinction between a timing observation and
        # an equal-output speedup if different serving schedules change tokens.
        strict = row["arms"][arm]["all_outputs_equal_gpu"]
        if not strict:
            bar.set_hatch("//")
        ax.text(bar.get_x()+bar.get_width()/2, value+.025, f"{value:.2f}"+("" if strict else "*"),
                ha="center",fontsize=8)
ax.set_xticks(loc, [k.removeprefix("fig4-").replace("-"," / ") for k,_ in profiles])
ax.set_xlabel("Fixed / dynamic tokens / branches (output length equals dynamic length)")
ax.set_ylabel("Speedup over SGLang GPU-only")
ax.set_title(f"Fixed-trace workflow replay · {models.pop()} · RTX 4090")
ax.set_ylim(0,max(b.get_height() for b in ax.patches)*1.2)
ax.legend(loc="upper left",ncols=3,frameon=False,fontsize=8)
if any(not row["arms"][arm]["all_outputs_equal_gpu"] for _,row in profiles for arm in ("kvflow","hmm")):
    fig.text(.98,.02,"* output differs from GPU-only reference",ha="right",fontsize=8)
ax.spines[["top","right"]].set_visible(False)
fig.savefig(args.out,dpi=160)
