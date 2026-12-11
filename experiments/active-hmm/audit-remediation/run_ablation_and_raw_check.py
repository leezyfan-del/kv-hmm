#!/usr/bin/env python3
"""Run 3-mechanism Ablation (Question 2) + Raw vs Repaired KVFlow Zero-Overhead Check (Question 3).

Ablation ladder (all CUDA Graph ON, strict same-decoder std, identical budgets & workloads):
  1. hicache-lru              : SGLang HiCache pure LRU, no prefetch, standard admission
  2. ablation-evict-only      : HSMM-aware eviction ONLY (--disable-prefetch --hmm-cache-keep-tails)
  3. ablation-evict-prefetch  : HSMM eviction + posterior-guided prefetch (--hmm-cache-keep-tails)
  4. hmm-full                 : Full 3 mechanisms (HSMM eviction + posterior prefetch + confirmation-boundary admission)

Zero-overhead check (Question 3):
  - Compares raw-kvflow-std (1224da8) vs kvflow-repaired-std (9212124) on nat-qwen3-b4-4096-64
    to prove the 4 crash-safety patches introduce ~0% latency overhead in non-crashing workloads.

Usage:
    python experiments/active-hmm/audit-remediation/run_ablation_and_raw_check.py \
        --device 0 --peer-reps 10 --b1-reps 5 --raw-reps 3 --resume
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import sys
import threading
import time

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
ABL_DIR = HERE / "runs-ablation"

sys.path.insert(0, str(HERE))
import metrics
import run_benchmarks as rb

ABLATION_ARMS = [
    "hicache-lru",
    "ablation-evict-only",
    "ablation-evict-prefetch",
    "hmm-full",
]


def ablation_arm_config(suite_name: str, arm: str):
    hmm_file = str(rb.MODEL_DIR / suite_name / "agent_hmm.json")
    if arm == "hicache-lru":
        return rb.AUDITED_TREE, "hicache", ["--hicache-wait-metrics"]
    if arm == "ablation-evict-only":
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", hmm_file,
            "--disable-prefetch",
            "--hmm-cache-keep-tails",
        ]
    if arm == "ablation-evict-prefetch":
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", hmm_file,
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
            "--hmm-cache-keep-tails",
        ]
    if arm == "hmm-full":
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", hmm_file,
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
        ]
    if arm == "raw-kvflow-std":
        return rb.RAW_BASE_TREE, "kvflow", []
    if arm == "kvflow-repaired-std":
        return rb.REPAIRED_TREE, "kvflow", ["--hicache-wait-metrics"]
    raise ValueError(f"Unknown ablation arm: {arm}")


def run_peer_c32_ablation(device: int, reps: int, resume: bool):
    suite_name = "nat-peer-qwen3-c32"
    data, _ = rb.load_full_workload(suite_name)
    agents = data["agents"]
    test_wfs = data["splits"]["test"]
    ctx = int(data["context"])
    max_new = int(data["max_new_tokens"])
    suite_dir = ABL_DIR / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    for rep in range(1, reps + 1):
        order = list(ABLATION_ARMS) if rep % 2 == 1 else list(reversed(ABLATION_ARMS))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = ablation_arm_config(suite_name, arm)
            use_hmm_wid = arm != "hicache-lru"
            with rb.launch_service(
                tree=tree,
                model_name="Qwen3-8B",
                mode=mode,
                device=device,
                ctx=ctx,
                gpu_slots=24576,
                host_gb=20,
                max_running=16,
                cg_max_bs=32,
                extra_flags=extra,
                out_dir=out_dir,
                mem_fraction="0.90",
                disable_overlap=False,
                chunked_prefill=1024,
            ) as (url, http, cfg, rev):
                # Warmup 2x per role matching run_nat_peer_c32
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        rb.post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")

                start_off = (out_dir / "server.log").stat().st_size
                start_gate = threading.Event()
                rows = []
                lock = threading.Lock()

                def worker(wf):
                    sess = requests.Session()
                    sess.trust_env = False
                    owner = wf["workflow_id"]
                    start_gate.wait()
                    for s_idx, st in enumerate(wf["steps"]):
                        role = st["agent"]
                        ids = agents[role] + st["suffix"]
                        ex = {"rid": f"{owner}-s{s_idx}"}
                        if use_hmm_wid:
                            ex["workflow_id"] = owner
                        res = rb.post_generate(sess, url, ids, role, max_new, **ex)
                        row = {
                            "workflow_id": owner,
                            "stage": s_idx,
                            "rid": ex["rid"],
                            "agent": role,
                            "output_ids": res["output_ids"],
                            "finish_reason": res["meta_info"]["finish_reason"],
                            "cached_tokens": res["meta_info"]["cached_tokens"],
                        }
                        with lock:
                            rows.append(row)

                t0 = time.perf_counter()
                with ThreadPoolExecutor(max_workers=len(test_wfs)) as pool:
                    futs = [pool.submit(worker, wf) for wf in test_wfs]
                    time.sleep(0.05)
                    start_gate.set()
                    for f in futs:
                        f.result()
                elapsed = time.perf_counter() - t0

                with (out_dir / "requests.jsonl").open("w") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

            internal_after = rb.read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = rb.parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            nd = metrics.non_degeneracy_report([r["output_ids"] for r in rows])
            rb.write_json(sum_path, {
                "suite": suite_name,
                "rep": rep,
                "arm": arm,
                "source_tree": str(tree),
                "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": elapsed,
                "requests": len(rows),
                "non_degeneracy": nd,
                "telemetry": telem,
            })
            print(f"[ablation {suite_name} rep {rep:02d}] {arm:24s}: {elapsed:.3f}s", flush=True)


def run_b1_suite_arms(suite_name: str, sub_name: str, arms: list[str], device: int, reps: int, resume: bool):
    data, _ = rb.load_full_workload(suite_name)
    agents = data["agents"]
    stages = data["stages"]
    test_runs = data["splits"]["test"]
    ctx = int(data["context"])
    max_new = int(data["max_new_tokens"])
    gpu_slots = 13824 if int(data["fixed_tokens"]) == 4096 else 25440
    host_gb = 16
    suite_dir = ABL_DIR / sub_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = ablation_arm_config(suite_name, arm)
            use_graph = arm in ("raw-kvflow-std", "kvflow-repaired-std")
            use_hmm_wid = arm in ("ablation-evict-only", "ablation-evict-prefetch", "hmm-full")
            with rb.launch_service(
                tree=tree,
                model_name="Qwen3-8B",
                mode=mode,
                device=device,
                ctx=ctx,
                gpu_slots=gpu_slots,
                host_gb=host_gb,
                max_running=32,
                cg_max_bs=32,
                extra_flags=extra,
                out_dir=out_dir,
                mem_fraction="0.90",
                disable_overlap=True,
                chunked_prefill=1024,
            ) as (url, http, cfg, rev):
                # Warmup 2x per role matching run_b1_natural_suite
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        rb.post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")

                start_off = (out_dir / "server.log").stat().st_size
                rows = []
                round_latencies = []
                updates = 0
                with (out_dir / "requests.jsonl").open("w") as req_f:
                    for r_idx, steps in enumerate(test_runs):
                        wid = f"{suite_name}-test-r{r_idx+1}"
                        t0 = time.perf_counter()
                        for s_idx, step in enumerate(steps):
                            role = step["agent"]
                            ids = agents[role] + step["suffix"]
                            rid = f"{wid}-s{s_idx}"
                            if use_graph:
                                rb.update_graph(http, url, stages, s_idx, role, updates)
                                updates += 1
                            ex = {"rid": rid}
                            if use_hmm_wid:
                                ex["workflow_id"] = wid
                            res = rb.post_generate(http, url, ids, role, max_new, **ex)
                            row = {
                                "round": r_idx + 1,
                                "stage": s_idx,
                                "rid": rid,
                                "agent": role,
                                "output_ids": res["output_ids"],
                                "finish_reason": res["meta_info"]["finish_reason"],
                                "cached_tokens": res["meta_info"]["cached_tokens"],
                            }
                            rows.append(row)
                            req_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        round_latencies.append(time.perf_counter() - t0)

            internal_after = rb.read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = rb.parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            nd = metrics.non_degeneracy_report([r["output_ids"] for r in rows])
            total_s = sum(round_latencies)
            rb.write_json(sum_path, {
                "suite": sub_name,
                "rep": rep,
                "arm": arm,
                "source_tree": str(tree),
                "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": total_s,
                "round_latencies_s": round_latencies,
                "requests": len(rows),
                "non_degeneracy": nd,
                "telemetry": telem,
            })
            print(f"[{sub_name} rep {rep:02d}] {arm:24s}: {total_s:.3f}s", flush=True)


def write_ablation_report():
    lines = ["# Mechanism Ablation & Raw-KVFlow Overhead Report (Questions 2 & 3)", ""]
    out_json = {}
    for sdir in sorted(ABL_DIR.iterdir()):
        if not sdir.is_dir():
            continue
        arms = {}
        telems = {}
        for p in sorted(sdir.glob("rep-*/**/summary.json")):
            s = json.loads(p.read_text())
            arms.setdefault(s["arm"], []).append(s["total_s"])
            telems.setdefault(s["arm"], []).append(s.get("telemetry", {}))
        if not arms:
            continue
        out_json[sdir.name] = {}
        lines.append(f"## `{sdir.name}`")
        lines.append("")
        lines.append("| Arm | n | Mean ± SD (s) | Speedup vs First Arm | Mean Cached Toks | Mean Host Hit | Mean H2D Prefetch | Mean D2H Writes | Mean Wait (ms) |")
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        ordered = [a for a in (ABLATION_ARMS + ["raw-kvflow-std", "kvflow-repaired-std"]) if a in arms]
        base_m = statistics.mean(arms[ordered[0]])
        for arm in ordered:
            vals = arms[arm]
            m = statistics.mean(vals)
            sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
            sp = base_m / m
            ts = telems[arm]
            avg = lambda k: statistics.mean([float(t.get(k, 0) or 0) for t in ts])
            lines.append(
                f"| `{arm}` | {len(vals)} | {m:.3f} ± {sd:.3f} | {sp:.4f}× | "
                f"{avg('cached_tokens_total'):.0f} | {avg('host_hit_tokens'):.0f} | "
                f"{avg('h2d_prefetch_tokens'):.0f} | {avg('d2h_write_ops'):.0f} | {avg('hicache_wait_ms'):.1f} |"
            )
            out_json[sdir.name][arm] = {"n": len(vals), "mean_s": m, "sd_s": sd, "speedup_vs_base": sp}
        lines.append("")

    md_path = HERE / "ABLATION_REPORT.md"
    json_path = HERE / "ablation_results.json"
    md_path.write_text("\n".join(lines) + "\n")
    json_path.write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n")
    print(md_path.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--peer-reps", type=int, default=10)
    p.add_argument("--b1-reps", type=int, default=5)
    p.add_argument("--raw-reps", type=int, default=3)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    ABL_DIR.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        if args.peer_reps > 0:
            run_peer_c32_ablation(args.device, args.peer_reps, args.resume)
        if args.b1_reps > 0:
            run_b1_suite_arms("nat-qwen3-b4-4096-64", "ablation-nat-qwen3-b4-4096-64", ABLATION_ARMS, args.device, args.b1_reps, args.resume)
        if args.raw_reps > 0:
            run_b1_suite_arms("nat-qwen3-b4-4096-64", "raw-vs-repaired-4096-64", ["raw-kvflow-std", "kvflow-repaired-std"], args.device, args.raw_reps, args.resume)
    write_ablation_report()


if __name__ == "__main__":
    main()
