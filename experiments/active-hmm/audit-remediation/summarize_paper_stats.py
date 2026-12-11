#!/usr/bin/env python3
"""Post-processing statistical & telemetry summary for all completed A800 runs (Questions 3 & 4).

Computes from existing runs/ (zero GPU required):
  - Mean ± Sample SD, 95% Confidence Interval (Student-t)
  - Paired two-sided t-test p-value (T(KVFlow) vs T(HMM) across paired rep 1..N)
  - Per-request P50 / P95 latency and throughput (req/s & tok/s)
  - Mechanism telemetry comparison (cached_tokens, host_hit_tokens, h2d_prefetch_tokens,
    d2h_write_ops, hicache_wait_ms, no_free_slots) explaining concurrent KVFlow regressions.

Outputs:
  - experiments/active-hmm/audit-remediation/PAPER_STATS_SUMMARY.md
  - experiments/active-hmm/audit-remediation/paper_stats_summary.json
"""
import json
import math
from pathlib import Path
import statistics

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
RUNS_DIR = HERE / "runs"


def ci95_halfwidth(vals: list[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    sd = statistics.stdev(vals)
    tcrit = float(stats.t.ppf(0.975, df=n - 1))
    return tcrit * sd / math.sqrt(n)


def req_latencies_from_jsonl(path: Path) -> list[float]:
    if not path.exists():
        return []
    lats = []
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        for k in ("latency_s", "e2e_s", "elapsed_s"):
            if k in r and r[k] is not None:
                lats.append(float(r[k]))
                break
    return lats


def main():
    out = {}
    md = [
        "# Paper-Ready Statistical & Mechanism Telemetry Summary (Questions 3 & 4)",
        "",
        "All `±` denote **Sample Standard Deviation (SD)** across independent interleaved repetitions; 95% CIs use exact Student-t critical values; p-values use **two-sided paired t-tests** over matched repetitions (`rep 1..N`).",
        "",
    ]

    for sdir in sorted(RUNS_DIR.iterdir()):
        if not sdir.is_dir() or sdir.name.endswith("-val-check"):
            continue
        # Map arm -> {rep_num: summary_dict}
        by_arm = {}
        req_lats = {}
        for p in sorted(sdir.glob("rep-*/**/summary.json")):
            s = json.loads(p.read_text())
            arm = s["arm"]
            rep = int(s["rep"])
            by_arm.setdefault(arm, {})[rep] = s
            lats = req_latencies_from_jsonl(p.with_name("requests.jsonl"))
            if lats:
                req_lats.setdefault(arm, []).extend(lats)

        if not by_arm:
            continue

        out[sdir.name] = {"arms": {}, "paired_tests": {}}
        md.append(f"## Suite: `{sdir.name}`")
        md.append("")
        md.append("| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |")
        md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")

        for arm in sorted(by_arm):
            reps = sorted(by_arm[arm])
            vals = [float(by_arm[arm][r]["total_s"]) for r in reps]
            reqs = [int(by_arm[arm][r].get("requests", 0)) for r in reps]
            m = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            hw = ci95_halfwidth(vals)
            thr = (statistics.mean(reqs) / m) if m > 0 and reqs else 0.0
            lats = req_lats.get(arm, [])
            p50 = float(np.percentile(lats, 50) * 1000.0) if lats else float("nan")
            p95 = float(np.percentile(lats, 95) * 1000.0) if lats else float("nan")
            p50_s = f"{p50:.1f}" if not math.isnan(p50) else "—"
            p95_s = f"{p95:.1f}" if not math.isnan(p95) else "—"
            md.append(
                f"| `{arm}` | {len(vals)} | {m:.3f} ± {sd:.3f} | [{m-hw:.3f}, {m+hw:.3f}] | {thr:.2f} | {p50_s} | {p95_s} |"
            )
            out[sdir.name]["arms"][arm] = {
                "n": len(vals), "mean_s": m, "sd_s": sd, "ci95": [m - hw, m + hw],
                "req_per_s": thr, "p50_ms": None if math.isnan(p50) else p50, "p95_ms": None if math.isnan(p95) else p95,
            }
        md.append("")

        # Paired tests for same-decoder KVFlow vs HMM
        pairs = [
            ("kvflow-repaired-std", "hmm-std"),
            ("kvflow-std", "hmm-std"),
            ("kvflow-repaired-pld", "hmm-pld"),
            ("kvflow-repaired-rolespec", "hmm-rolespec"),
            ("gpu-std", "hmm-std"),
        ]
        paired_lines = []
        for a, b in pairs:
            if a in by_arm and b in by_arm:
                common = sorted(set(by_arm[a]) & set(by_arm[b]))
                if len(common) >= 2:
                    va = [float(by_arm[a][r]["total_s"]) for r in common]
                    vb = [float(by_arm[b][r]["total_s"]) for r in common]
                    sp = statistics.mean(va) / statistics.mean(vb)
                    t_stat, p_val = stats.ttest_rel(va, vb)
                    paired_lines.append(
                        f"- **`{a}` vs `{b}`** (`n={len(common)}` paired): speedup = **{sp:.4f}×**, paired t = `{t_stat:.3f}`, **p = `{p_val:.2e}`**"
                    )
                    out[sdir.name]["paired_tests"][f"{a}_vs_{b}"] = {
                        "n": len(common), "speedup": sp, "t_stat": float(t_stat), "p_value": float(p_val)
                    }
        if paired_lines:
            md.extend(paired_lines)
            md.append("")

        # Telemetry comparison table (Question 3 explanation)
        tel_arms = [a for a in ("gpu-std", "kvflow-repaired-std", "kvflow-std", "hmm-std") if a in by_arm]
        if tel_arms:
            md.append("**Mechanism Telemetry (mean across reps):**")
            md.append("")
            md.append("| Arm | Cached Tokens | Host Hit Tokens | H2D Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |")
            md.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
            for arm in tel_arms:
                ts = [by_arm[arm][r].get("telemetry", {}) for r in sorted(by_arm[arm])]
                avg = lambda k: statistics.mean([float(t.get(k, 0) or 0) for t in ts])
                md.append(
                    f"| `{arm}` | {avg('cached_tokens_total'):.0f} | {avg('host_hit_tokens'):.0f} | "
                    f"{avg('h2d_prefetch_tokens'):.0f} | {avg('d2h_write_ops'):.0f} | "
                    f"{avg('hicache_wait_ms'):.1f} | {avg('no_free_slots'):.1f} |"
                )
            md.append("")

    md_path = HERE / "PAPER_STATS_SUMMARY.md"
    json_path = HERE / "paper_stats_summary.json"
    md_path.write_text("\n".join(md) + "\n")
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(md_path.read_text())
    print(f"Saved: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
