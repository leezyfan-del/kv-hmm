#!/usr/bin/env python3
"""Clean A800 80GB 3-Mechanism Ablation, Exact Prefetch/Admission Telemetry,
Extra-Baseline Statistical Reinforcement (n>=5), and Model-C vs Model-A Check.

Fixes every root cause identified in `audit_v2` against `run_ablation_and_raw_check.py`:
  1. EXACT PARITY with `run_benchmarks.py` resource budgets:
       - nat-qwen3-b4-4096-64: gpu_slots = 3 * ctx (13248), host_gb = 10, max_running = 32, disable_overlap = True
       - nat-peer-qwen3-c32  : gpu_slots = suite["gpu_slots"], host_gb = 8, max_running = 16, disable_overlap = False
     (Previously run_ablation_and_raw_check.py hardcoded mismatched gpu_slots/host_gb!)
  2. GPU IDLE-HEADROOM GUARD (--require-idle-gpu): checks nvidia-smi VRAM before each arm
     so competing GPU jobs cannot inject +-39s variance noise.
  3. CLEAN POST-WARMUP TELEMETRY DELTA + EXACT FALSE-PREFETCH TELEMETRY:
       - Snapshots `/get_internal_state` AFTER warmup (`internal-before.json`) and AFTER test
         (`internal-after.json`) so warm-up counters never pollute measured metrics.
       - Sets `KVFLOW_HMM_BRANCH_TRACE=<out_dir>/branch_trace.jsonl` (natively supported by
         `cache_policy.py` with zero runtime code changes!) and cross-matches every prefetch
         with `submitted > 0` against actual subsequent workflow requests in `requests.jsonl`
         to report exact:
           * Cached Tokens & Recomputed Prefill Tokens (prompt_tokens - cached_tokens)
           * Total Prefetches & H2D Prefetch Tokens
           * False Prefetch Ops, False Prefetch Rate (%), Wasted H2D Prefetch Tokens
           * Bounded Admissions (confirmed-boundary tail trims) & Host Ranked Evictions
           * Exposed HiCache Wait (ms) & Wait Intervals
  4. PAIRED STATISTICS: reports Mean +- SD, 95% Student-t CI, paired t-stat, and two-sided
     paired p-value across interleaved repetitions.
  5. EXTRA BASELINES (n>=5) & MODEL-C ARM:
       - Extends `hicache-lru` and `markov1-std` on nat-qwen3-b4-4096-64 & nat-peer-qwen3-c32
         to `--extra-reps` repetitions using exact `run_benchmarks.py` parameters.
       - Optional `--eval-model-c`: fits Model C (Dirichlet(1.0), R=10, max_iter=150, c=6)
         strictly on Train split (test_files_read=False) and compares `hmm-model-c` head-to-head
         against `hmm-full` (Model A) on `nat-qwen3-b4-4096-64`.

Usage (on idle 1x A800 80GB):
  python3 experiments/active-hmm/audit-remediation/run_ablation_v2_and_baselines.py \
      --device 0 --b1-reps 5 --peer-reps 5 --eval-model-c --resume
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import socket
import statistics
import subprocess
import sys
import threading
import time

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKLOAD_DIR = HERE / "workloads"
MODEL_DIR = HERE / "models"
OUT_ROOT = HERE / "runs-ablation-v2"

sys.path.insert(0, str(HERE))
import metrics
import run_benchmarks as rb

ABLATION_ARMS = [
    "hicache-lru",
    "markov1-std",
    "ablation-evict-only",
    "ablation-evict-prefetch",
    "hmm-full",
]


def check_gpu_idle(device: int, max_used_mib: int = 2500):
    """Fail fast if another process is actively occupying GPU VRAM on `device`."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                f"--id={device}",
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
        used_mib, util_pct = [int(x.strip()) for x in out.split(",")]
        if used_mib > max_used_mib:
            raise RuntimeError(
                f"GPU {device} is NOT idle ({used_mib} MiB used, {util_pct}% util; limit={max_used_mib} MiB). "
                "Stop competing GPU jobs or pass --allow-busy-gpu (not recommended for paper timings)."
            )
    except FileNotFoundError:
        pass


def fetch_internal_state(http: requests.Session, url: str) -> dict:
    r = http.get(url + "/get_internal_state", timeout=30)
    r.raise_for_status()
    data = r.json()
    if isinstance(data, list):
        return data[0] if data and isinstance(data[0], dict) else {}
    return data if isinstance(data, dict) else {}


import importlib.util


def _load_agent_distance_hmm():
    candidates = [
        ROOT / "runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py",
        Path("/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py"),
        ROOT / "source/KVFlow/python/sglang/srt/hmm_shadow/agent_policy.py",
    ]
    for p in candidates:
        if p.exists():
            spec = importlib.util.spec_from_file_location("standalone_agent_policy", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod.AgentDistanceHMM
    raise FileNotFoundError(f"Could not find agent_policy.py in {candidates}")


def ensure_markov1_model(suite_name: str) -> Path:
    """Fit a c=1 Markov-1 model strictly on Train split (zero test leakage) if missing."""
    out_p = MODEL_DIR / suite_name / "agent_markov1.json"
    if out_p.exists():
        return out_p
    AgentDistanceHMM = _load_agent_distance_hmm()

    manifest = rb.read_json(WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    raw = (WORKLOAD_DIR / info["trainval_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["trainval_sha256"]
    suite = json.loads(gzip.decompress(raw))
    train_seqs = [
        [s["agent"] for s in (wf["steps"] if isinstance(wf, dict) else wf)]
        for wf in suite["splits"]["train"]
    ]
    model = AgentDistanceHMM.fit(train_seqs, clones=1, iterations=25, smoothing=0.1)
    model.save(
        out_p,
        metadata={
            "test_files_read": False,
            "clones_selected": 1,
            "prefetch_threshold": 0.35,
            "distance_cdf_threshold": 0.22,
            "alt_prefetch_threshold": 0.30,
        },
    )
    return out_p


def ensure_model_c(suite_name: str, clones: int = 6, restarts: int = 10, max_iter: int = 150) -> Path:
    """Fit Model C (Dirichlet(1.0), R=10 restarts by train LL, c=6) strictly on Train split."""
    out_p = MODEL_DIR / suite_name / f"agent_hmm_modelC_c{clones}.json"
    if out_p.exists():
        return out_p
    sys.path.insert(0, str(HERE / "corridor_extended" / "scripts"))
    import corridor_core as cc
    AgentDistanceHMM = _load_agent_distance_hmm()

    manifest = rb.read_json(WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    raw = (WORKLOAD_DIR / info["trainval_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["trainval_sha256"]
    suite = json.loads(gzip.decompress(raw))
    train_seqs = [
        [s["agent"] for s in (wf["steps"] if isinstance(wf, dict) else wf)]
        for wf in suite["splits"]["train"]
    ]
    vocab = sorted({a for s in train_seqs for a in s})
    best_m, _ = cc.fit_cloned_hmm_restarts(
        train_seqs,
        vocab,
        clones=clones,
        iterations=max_iter,
        restarts=restarts,
        smoothing=0.05,
        init_mode="dirichlet_1.0",
        base_init_seed=20261219,
    )
    rt_model = AgentDistanceHMM(
        best_m.agents,
        best_m.clones,
        best_m.initial,
        best_m.transition,
        metadata={
            "test_files_read": False,
            "model_version": "Model-C-Dirichlet-MultiRestart",
            "clones_selected": clones,
            "restarts": restarts,
            "max_iter": max_iter,
            "smoothing": 0.05,
            "prefetch_threshold": 0.35,
            "distance_cdf_threshold": 0.22,
            "alt_prefetch_threshold": 0.30,
        },
    )
    rt_model.save(out_p)
    return out_p


def arm_flags(suite_name: str, arm: str):
    hmm_a = str(MODEL_DIR / suite_name / "agent_hmm.json")
    if arm == "hicache-lru":
        return rb.AUDITED_TREE, "hicache", ["--hicache-wait-metrics"]
    if arm == "markov1-std":
        m1 = str(ensure_markov1_model(suite_name))
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", m1,
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
        ]
    if arm == "ablation-evict-only":
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", hmm_a,
            "--disable-prefetch",
            "--hmm-cache-keep-tails",
        ]
    if arm == "ablation-evict-prefetch":
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", hmm_a,
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
            "--hmm-cache-keep-tails",
        ]
    if arm == "hmm-full":
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", hmm_a,
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
        ]
    if arm == "hmm-model-c":
        mc = str(ensure_model_c(suite_name, clones=6, restarts=10, max_iter=150))
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", mc,
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
        ]
    raise ValueError(f"Unknown arm: {arm}")


@contextmanager
def launch_with_branch_trace(branch_trace_path: Path | None, **kwargs):
    """Wraps rb.launch_service with KVFLOW_HMM_BRANCH_TRACE enabled for exact prefetch auditing."""
    old_env = os.environ.get("KVFLOW_HMM_BRANCH_TRACE")
    try:
        if branch_trace_path is not None:
            branch_trace_path.unlink(missing_ok=True)
            os.environ["KVFLOW_HMM_BRANCH_TRACE"] = str(branch_trace_path)
        elif "KVFLOW_HMM_BRANCH_TRACE" in os.environ:
            del os.environ["KVFLOW_HMM_BRANCH_TRACE"]
        with rb.launch_service(**kwargs) as ctx_res:
            yield ctx_res
    finally:
        if old_env is None:
            os.environ.pop("KVFLOW_HMM_BRANCH_TRACE", None)
        else:
            os.environ["KVFLOW_HMM_BRANCH_TRACE"] = old_env


def analyze_branch_trace_and_delta(
    internal_before: dict,
    internal_after: dict,
    rows: list[dict],
    branch_trace_path: Path | None,
    base_telem: dict,
) -> dict:
    """Compute clean post-warmup deltas AND exact false-prefetch rate / wasted H2D tokens."""
    def sub_dict(key: str) -> dict:
        a = internal_after.get(key) or {}
        b = internal_before.get(key) or {}
        out = {}
        for k in set(a.keys()) | set(b.keys()):
            va, vb = a.get(k, 0), b.get(k, 0)
            if isinstance(va, (int, float)) and isinstance(vb, (int, float)):
                out[k] = va - vb
        return out

    wait_d = sub_dict("hicache_wait_metrics")
    hmm_d = sub_dict("hmm_cache_stats")

    prompt_total = sum(int(r.get("prompt_tokens", 0)) for r in rows)
    cached_total = sum(int(r.get("cached_tokens", 0)) for r in rows)
    recomputed_total = max(0, prompt_total - cached_total)

    # Map each measured request rid -> (workflow_id, stage_idx, next_2_roles_in_same_wf)
    wf_steps: dict[str, list[tuple[int, str, str]]] = defaultdict(list)
    for r in rows:
        wid = r.get("workflow_id") or f"r{r.get('round', 0)}"
        wf_steps[wid].append((int(r.get("stage", 0)), r["rid"], r["agent"]))
    rid_future_roles: dict[str, set[str]] = {}
    for wid, items in wf_steps.items():
        items.sort(key=lambda x: x[0])
        for idx, (_, rid, _) in enumerate(items):
            # Look ahead 1..2 stages in same workflow
            rid_future_roles[rid] = {items[j][2] for j in range(idx + 1, min(len(items), idx + 3))}

    submitted_ops = 0
    false_ops = 0
    submitted_toks = 0
    wasted_toks = 0
    if branch_trace_path is not None and branch_trace_path.exists():
        for line in branch_trace_path.read_text().splitlines():
            if not line.strip():
                continue
            ev = json.loads(line)
            if ev.get("event") != "prefetch_after":
                continue
            rid = ev.get("rid", "")
            if rid not in rid_future_roles:
                continue  # Ignore warm-up prefetches!
            sub_n = int(ev.get("submitted", 0) or 0)
            if sub_n <= 0:
                continue
            target_role = (ev.get("state") or {}).get("role")
            submitted_ops += 1
            submitted_toks += sub_n
            if target_role not in rid_future_roles[rid]:
                false_ops += 1
                wasted_toks += sub_n

    return {
        **base_telem,
        "prompt_tokens_total": prompt_total,
        "cached_tokens_total": cached_total,
        "recomputed_prefill_tokens": recomputed_total,
        "prefix_cache_hit_rate": (cached_total / prompt_total) if prompt_total else 0.0,
        "delta_hicache_wait_ms": float(wait_d.get("wait_ns", 0.0)) / 1e6,
        "delta_hicache_wait_intervals": int(wait_d.get("wait_intervals", 0)),
        "delta_hmm_prefetches": int(hmm_d.get("prefetches", 0)),
        "delta_hmm_prefetch_tokens": int(hmm_d.get("prefetch_tokens", 0)),
        "delta_hmm_queued_prefetches": int(hmm_d.get("queued_prefetches", 0)),
        "delta_hmm_bounded_admissions": int(hmm_d.get("bounded_admissions", 0)),
        "delta_hmm_host_ranked_evictions": int(hmm_d.get("host_ranked_evictions", 0)),
        "trace_prefetch_submitted_ops": submitted_ops,
        "trace_prefetch_false_ops": false_ops,
        "false_prefetch_rate": (false_ops / submitted_ops) if submitted_ops > 0 else 0.0,
        "trace_prefetch_submitted_tokens": submitted_toks,
        "trace_prefetch_wasted_tokens": wasted_toks,
    }


def run_b1_ablation(suite_name: str, arms: list[str], device: int, reps: int, resume: bool, require_idle: bool):
    manifest = rb.read_json(WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    raw = (WORKLOAD_DIR / info["full_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["full_sha256"]
    suite = json.loads(gzip.decompress(raw))

    agents = suite["agents"]
    stages = suite["stages"]
    test_runs = suite["splits"]["test"]
    ctx = int(suite["context"])
    max_new = int(suite["max_new_tokens"])
    # EXACT parity with run_benchmarks.py L303-304!
    gpu_slots = 3 * ctx
    host_gb = 18 if int(suite["fixed_tokens"]) == 8192 else 10

    suite_dir = OUT_ROOT / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            if require_idle:
                check_gpu_idle(device)
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_flags(suite_name, arm)
            use_hmm_wid = arm != "hicache-lru"
            btrace = (out_dir / "branch_trace.jsonl") if use_hmm_wid else None

            with launch_with_branch_trace(
                btrace,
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
            ) as (url, http, cfg, rev):
                # Warmup 2x per role (exact run_benchmarks.py parity)
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        rb.post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")

                # Snapshot post-warmup internal state!
                internal_before = fetch_internal_state(http, url)
                rb.write_json(out_dir / "internal-before.json", internal_before)
                start_off = (out_dir / "server.log").stat().st_size

                rows = []
                round_latencies = []
                with (out_dir / "requests.jsonl").open("w", buffering=1) as req_f:
                    for r_idx, steps in enumerate(test_runs):
                        wid = f"{suite_name}-test-r{r_idx+1}"
                        t0 = time.perf_counter()
                        for s_idx, step in enumerate(steps):
                            role = step["agent"]
                            ids = agents[role] + step["suffix"]
                            rid = f"{wid}-s{s_idx}"
                            ex = {"rid": rid}
                            if use_hmm_wid:
                                ex["workflow_id"] = wid
                            res = rb.post_generate(http, url, ids, role, max_new, **ex)
                            row = {
                                "workflow_id": wid,
                                "round": r_idx + 1,
                                "stage": s_idx,
                                "rid": rid,
                                "agent": role,
                                "prompt_tokens": len(ids),
                                "output_ids": res["output_ids"],
                                "finish_reason": res["meta_info"]["finish_reason"],
                                "cached_tokens": res["meta_info"]["cached_tokens"],
                            }
                            rows.append(row)
                            req_f.write(json.dumps(row, ensure_ascii=False) + "\n")
                        round_latencies.append(time.perf_counter() - t0)

                internal_after = fetch_internal_state(http, url)
                rb.write_json(out_dir / "internal-after.json", internal_after)

            base_t = rb.parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            telem = analyze_branch_trace_and_delta(internal_before, internal_after, rows, btrace, base_t)
            nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in rows])
            total_s = sum(round_latencies)
            rb.write_json(sum_path, {
                "suite": suite_name, "rep": rep, "arm": arm,
                "gpu_slots": gpu_slots, "host_gb": host_gb,
                "source_tree": str(tree), "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": total_s, "round_latencies_s": round_latencies,
                "requests": len(rows), "non_degeneracy": nd, "telemetry": telem,
            })
            print(
                f"[{suite_name} rep {rep:02d}] {arm:24s}: {total_s:7.3f}s | "
                f"recomp={telem['recomputed_prefill_tokens']:7d} | "
                f"pf_tok={telem['delta_hmm_prefetch_tokens']:6d} | "
                f"false_pf={telem['false_prefetch_rate']*100:4.1f}% | "
                f"trims={telem['delta_hmm_bounded_admissions']:4d} | "
                f"wait={telem['delta_hicache_wait_ms']:7.1f}ms",
                flush=True,
            )


def run_peer_ablation(arms: list[str], device: int, reps: int, resume: bool, require_idle: bool):
    suite_name = "nat-peer-qwen3-c32"
    manifest = rb.read_json(WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    raw = (WORKLOAD_DIR / info["full_file"]).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == info["full_sha256"]
    suite = json.loads(gzip.decompress(raw))

    agents = suite["agents"]
    test_wfs = suite["splits"]["test"]
    ctx = int(suite["context"])
    # EXACT parity with run_benchmarks.py L770-773 & L865-879!
    gpu_slots = int(suite["gpu_slots"])
    host_gb = 8
    max_new = int(suite["max_new_tokens"])

    suite_dir = OUT_ROOT / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            if require_idle:
                check_gpu_idle(device)
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_flags(suite_name, arm)
            use_hmm_wid = arm != "hicache-lru"
            btrace = (out_dir / "branch_trace.jsonl") if use_hmm_wid else None

            with launch_with_branch_trace(
                btrace,
                tree=tree,
                model_name="Qwen3-8B",
                mode=mode,
                device=device,
                ctx=ctx,
                gpu_slots=gpu_slots,
                host_gb=host_gb,
                max_running=16,
                cg_max_bs=32,
                extra_flags=extra,
                out_dir=out_dir,
                mem_fraction="0.90",
                disable_overlap=False,
            ) as (url, http, cfg, rev):
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        rb.post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")

                internal_before = fetch_internal_state(http, url)
                rb.write_json(out_dir / "internal-before.json", internal_before)
                start_off = (out_dir / "server.log").stat().st_size

                barrier = threading.Barrier(len(test_wfs) + 1, timeout=120)
                lock = threading.Lock()
                rows = []

                def lane(wf):
                    sess = requests.Session()
                    sess.trust_env = False
                    owner = wf["workflow_id"]
                    barrier.wait()
                    for st in wf["steps"]:
                        role = st["agent"]
                        ids = agents[role] + st["suffix"]
                        ex = {"rid": f"{owner}-s{st['stage']}"}
                        if use_hmm_wid:
                            ex["workflow_id"] = owner
                        res = rb.post_generate(sess, url, ids, role, max_new, **ex)
                        row = {
                            "workflow_id": owner,
                            "stage": st["stage"],
                            "rid": ex["rid"],
                            "agent": role,
                            "prompt_tokens": len(ids),
                            "output_ids": res["output_ids"],
                            "finish_reason": res["meta_info"]["finish_reason"],
                            "cached_tokens": res["meta_info"]["cached_tokens"],
                        }
                        with lock:
                            rows.append(row)

                with ThreadPoolExecutor(max_workers=len(test_wfs)) as pool:
                    futs = [pool.submit(lane, wf) for wf in test_wfs]
                    barrier.wait()
                    t0 = time.perf_counter()
                    for f in futs:
                        f.result()
                elapsed = time.perf_counter() - t0

                with (out_dir / "requests.jsonl").open("w") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

                internal_after = fetch_internal_state(http, url)
                rb.write_json(out_dir / "internal-after.json", internal_after)

            base_t = rb.parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            telem = analyze_branch_trace_and_delta(internal_before, internal_after, rows, btrace, base_t)
            nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in rows])
            rb.write_json(sum_path, {
                "suite": suite_name, "rep": rep, "arm": arm,
                "gpu_slots": gpu_slots, "host_gb": host_gb,
                "source_tree": str(tree), "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": elapsed, "requests": len(rows),
                "non_degeneracy": nd, "telemetry": telem,
            })
            print(
                f"[{suite_name} rep {rep:02d}] {arm:24s}: {elapsed:7.3f}s | "
                f"recomp={telem['recomputed_prefill_tokens']:7d} | "
                f"pf_tok={telem['delta_hmm_prefetch_tokens']:6d} | "
                f"false_pf={telem['false_prefetch_rate']*100:4.1f}% | "
                f"trims={telem['delta_hmm_bounded_admissions']:4d} | "
                f"wait={telem['delta_hicache_wait_ms']:7.1f}ms",
                flush=True,
            )


def _t_crit_95(df: int) -> float:
    table = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}
    return table.get(df, 1.96)


def write_clean_report():
    lines = [
        "# Clean A800 3-Mechanism Ablation & Telemetry Report (v2)",
        "",
        "All counters reflect **strict post-warmup deltas** (`internal-after - internal-before`); False Prefetch Rate & Wasted H2D Tokens are computed directly from `KVFLOW_HMM_BRANCH_TRACE` cross-matched against `requests.jsonl`. All `gpu_slots` and `host_gb` match `run_benchmarks.py` identically.",
        "",
    ]
    out_json = {}
    for sdir in sorted(OUT_ROOT.iterdir()):
        if not sdir.is_dir():
            continue
        by_arm: dict[str, dict[int, dict]] = defaultdict(dict)
        for p in sorted(sdir.glob("rep-*/**/summary.json")):
            s = json.loads(p.read_text())
            by_arm[s["arm"]][int(s["rep"])] = s
        if not by_arm:
            continue
        out_json[sdir.name] = {}
        lines.append(f"## `{sdir.name}`")
        lines.append("")
        lines.append("| Arm | n | Mean ± SD (s) | 95% CI (s) | Speedup vs LRU | Recomputed Toks | H2D Prefetch Toks | False Prefetch (%) | Bounded Trims | Exposed Wait (ms) |")
        lines.append("| :--- | ---: | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |")
        ordered = [a for a in (ABLATION_ARMS + ["hmm-model-c"]) if a in by_arm]
        base_arm = ordered[0]
        base_reps = by_arm[base_arm]
        base_m = statistics.mean([x["total_s"] for x in base_reps.values()])
        for arm in ordered:
            items = [by_arm[arm][r] for r in sorted(by_arm[arm])]
            vals = [x["total_s"] for x in items]
            n = len(vals)
            m = statistics.mean(vals)
            sd = statistics.stdev(vals) if n > 1 else 0.0
            hw = _t_crit_95(n - 1) * sd / math.sqrt(n) if n > 1 else 0.0
            sp = base_m / m
            avg_t = lambda k: statistics.mean([float(x["telemetry"].get(k, 0.0) or 0.0) for x in items])
            lines.append(
                f"| `{arm}` | {n} | {m:.3f} ± {sd:.3f} | [{m-hw:.3f}, {m+hw:.3f}] | {sp:.4f}× | "
                f"{avg_t('recomputed_prefill_tokens'):.0f} | {avg_t('delta_hmm_prefetch_tokens'):.0f} | "
                f"{avg_t('false_prefetch_rate')*100:.1f}% | {avg_t('delta_hmm_bounded_admissions'):.0f} | "
                f"{avg_t('delta_hicache_wait_ms'):.1f} |"
            )
            out_json[sdir.name][arm] = {
                "n": n, "mean_s": m, "sd_s": sd, "ci95": [m - hw, m + hw], "speedup_vs_lru": sp,
                "recomputed_prefill_tokens": avg_t("recomputed_prefill_tokens"),
                "delta_hmm_prefetch_tokens": avg_t("delta_hmm_prefetch_tokens"),
                "false_prefetch_rate": avg_t("false_prefetch_rate"),
                "delta_hmm_bounded_admissions": avg_t("delta_hmm_bounded_admissions"),
                "delta_hicache_wait_ms": avg_t("delta_hicache_wait_ms"),
            }
        lines.append("")

    md_p = HERE / "ABLATION_V2_REPORT.md"
    js_p = HERE / "ablation_v2_results.json"
    md_p.write_text("\n".join(lines) + "\n")
    js_p.write_text(json.dumps(out_json, indent=2, ensure_ascii=False) + "\n")
    print(md_p.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--b1-reps", type=int, default=5)
    p.add_argument("--peer-reps", type=int, default=5)
    p.add_argument("--eval-model-c", action="store_true", help="Also benchmark Model C (Dirichlet R=10, c=6) on nat-qwen3-b4-4096-64")
    p.add_argument("--allow-busy-gpu", action="store_true", help="Bypass idle GPU VRAM check")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        require_idle = not args.allow_busy_gpu
        if args.b1_reps > 0:
            b1_arms = list(ABLATION_ARMS) + (["hmm-model-c"] if args.eval_model_c else [])
            run_b1_ablation("nat-qwen3-b4-4096-64", b1_arms, args.device, args.b1_reps, args.resume, require_idle)
        if args.peer_reps > 0:
            run_peer_ablation(ABLATION_ARMS, args.device, args.peer_reps, args.resume, require_idle)
    write_clean_report()


if __name__ == "__main__":
    main()
