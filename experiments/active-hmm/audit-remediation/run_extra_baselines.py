#!/usr/bin/env python3
"""Run matched extra baselines on the exact same A800 server configs:
  1. hicache-lru : Generic SGLang HiCache (LRU eviction, no graph, no prefetch)
                   on fig5-llama-1024-c64, nat-qwen3-b4-8192-32, nat-qwen3-b4-4096-64,
                   nat-peer-qwen3-c32, fig5-qwen-1024-c10 (32B), fig5-qwen-512-c20 (32B).
  2. markov1-std : Online 1-clone Markov-1 KV-cache policy (clones=1, zero latent cloning)
                   on nat-peer-qwen3-c32 and nat-qwen3-b4-4096-64.

All arms use the EXACT same model, CUDA Graph, gpu_slots, host_gb, max_running, and
workload splits as run_benchmarks.py and run_qwen_fig5_h100.py.

Usage:
    python experiments/active-hmm/audit-remediation/run_extra_baselines.py --device 0 --reps 3 --resume
    python experiments/active-hmm/audit-remediation/run_extra_baselines.py --report-only
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT_ROOT = HERE / "runs-extra-baselines"
MARKOV_DIR = HERE / "models-markov1"

sys.path.insert(0, str(HERE))
import run_benchmarks as rb

ALL_SUITES = [
    "nat-peer-qwen3-c32",
    "nat-qwen3-b4-4096-64",
    "nat-qwen3-b4-8192-32",
    "fig5-llama-1024-c64",
    "fig5-qwen-1024-c10",
    "fig5-qwen-512-c20",
]


def ensure_markov1_model(suite_name: str) -> Path:
    """Fit a strict 1-clone Markov-1 model on the suite's Train split only."""
    mpath = MARKOV_DIR / suite_name / "markov1_hmm.json"
    if mpath.exists():
        return mpath
    mpath.parent.mkdir(parents=True, exist_ok=True)
    for cand in (rb.AUDITED_TREE / "python", ROOT / "source/KVFlow/python"):
        if cand.is_dir() and str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
            break
    from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM

    manifest = rb.read_json(rb.WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    data = json.loads(gzip.decompress((rb.WORKLOAD_DIR / info["trainval_file"]).read_bytes()))
    train_seqs = []
    for wf in data["splits"]["train"]:
        if isinstance(wf, list):
            train_seqs.append([s["agent"] for s in wf])
        elif isinstance(wf, dict) and "steps" in wf:
            train_seqs.append([s["agent"] for s in wf["steps"]])
    model = AgentDistanceHMM.fit(train_seqs, clones=1, iterations=20)
    model.save(mpath)
    return mpath


def arm_launch_args(suite_name: str, arm: str):
    if arm == "hicache-lru":
        return rb.AUDITED_TREE, "hicache", ["--hicache-wait-metrics"]
    if arm == "markov1-std":
        mpath = ensure_markov1_model(suite_name)
        return rb.AUDITED_TREE, "kvflow", [
            "--hicache-wait-metrics",
            "--hmm-cache-model", str(mpath),
            "--hmm-cache-prefix-lookahead",
            "--hmm-cache-host-lookahead",
        ]
    raise ValueError(f"Unknown arm: {arm}")


def run_nat_peer_c32(device: int, reps: int, resume: bool):
    suite_name = "nat-peer-qwen3-c32"
    manifest = rb.read_json(rb.WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    suite = json.loads(gzip.decompress((rb.WORKLOAD_DIR / info["full_file"]).read_bytes()))
    agents, test_wfs = suite["agents"], suite["splits"]["test"]
    ctx, gpu_slots, host_gb, max_new = suite["context"], suite["gpu_slots"], 8, suite["max_new_tokens"]

    sys.path.insert(0, str(ROOT / "experiments/active-hmm/paper-matched/fig7"))
    from replay import client as fig7_client

    arms = ["hicache-lru", "markov1-std"]
    for rep in range(1, reps + 1):
        order = arms if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = OUT_ROOT / suite_name / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_launch_args(suite_name, arm)
            use_wid = (arm == "markov1-std")
            with rb.launch_service(
                tree=tree, model_name="Qwen3-8B", mode=mode, device=device,
                ctx=ctx, gpu_slots=gpu_slots, host_gb=host_gb,
                max_running=16, cg_max_bs=32, extra_flags=extra,
                out_dir=out_dir, mem_fraction="0.90", disable_overlap=False,
            ) as (url, http, cfg, rev):
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        rb.post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")
                start_off = (out_dir / "server.log").stat().st_size
                barrier = threading.Barrier(len(test_wfs) + 1, timeout=120)
                lock, rows = threading.Lock(), []

                def lane(wf):
                    wid = wf["workflow_id"]
                    with fig7_client() as c_http:
                        barrier.wait()
                        for step in wf["steps"]:
                            role = step["agent"]
                            ids = agents[role] + step["suffix"]
                            ex = {"rid": f"{wid}-s{step['stage']}"}
                            if use_wid:
                                ex["workflow_id"] = wid
                            res = rb.post_generate(c_http, url, ids, role, max_new, **ex)
                            with lock:
                                rows.append({
                                    "rid": ex["rid"], "agent": role,
                                    "output_ids": res["output_ids"],
                                    "cached_tokens": res["meta_info"]["cached_tokens"],
                                })

                with ThreadPoolExecutor(32) as pool:
                    tasks = [pool.submit(lane, wf) for wf in test_wfs]
                    barrier.wait()
                    t0 = time.perf_counter()
                    for t in tasks:
                        t.result()
                    elapsed = time.perf_counter() - t0

            ia = rb.read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = rb.parse_server_telemetry(out_dir / "server.log", start_off, ia, rows)
            rb.write_json(sum_path, {
                "suite": suite_name, "rep": rep, "arm": arm, "total_s": elapsed,
                "requests": len(rows), "cached_tokens": sum(r["cached_tokens"] for r in rows),
                "telemetry": telem,
            })
            print(f"[extra {suite_name} rep {rep:02d}] {arm:14s}: {elapsed:.3f}s | cached={sum(r['cached_tokens'] for r in rows)}", flush=True)


def run_b1_natural(suite_name: str, arms: list[str], device: int, reps: int, resume: bool):
    manifest = rb.read_json(rb.WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    suite = json.loads(gzip.decompress((rb.WORKLOAD_DIR / info["full_file"]).read_bytes()))
    agents, test_runs = suite["agents"], suite["splits"]["test"]
    ctx = suite["context"]
    gpu_slots = 3 * ctx
    host_gb = 18 if suite["fixed_tokens"] == 8192 else 10
    max_new = suite["max_new_tokens"]

    for rep in range(1, reps + 1):
        order = arms if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = OUT_ROOT / suite_name / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_launch_args(suite_name, arm)
            use_wid = (arm == "markov1-std")
            with rb.launch_service(
                tree=tree, model_name="Qwen3-8B", mode=mode, device=device,
                ctx=ctx, gpu_slots=gpu_slots, host_gb=host_gb,
                max_running=32, cg_max_bs=32, extra_flags=extra,
                out_dir=out_dir, mem_fraction="0.90", disable_overlap=True,
            ) as (url, http, cfg, rev):
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        rb.post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")
                start_off = (out_dir / "server.log").stat().st_size
                rows, round_lat = [], []
                for r_idx, steps in enumerate(test_runs):
                    wid = f"{suite_name}-test-r{r_idx+1}"
                    t0 = time.perf_counter()
                    for s_idx, step in enumerate(steps):
                        role = step["agent"]
                        ids = agents[role] + step["suffix"]
                        ex = {"rid": f"{wid}-s{s_idx}"}
                        if use_wid:
                            ex["workflow_id"] = wid
                        res = rb.post_generate(http, url, ids, role, max_new, **ex)
                        rows.append({
                            "rid": ex["rid"], "agent": role,
                            "output_ids": res["output_ids"],
                            "cached_tokens": res["meta_info"]["cached_tokens"],
                        })
                    round_lat.append(time.perf_counter() - t0)

            total_s = sum(round_lat)
            ia = rb.read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = rb.parse_server_telemetry(out_dir / "server.log", start_off, ia, rows)
            rb.write_json(sum_path, {
                "suite": suite_name, "rep": rep, "arm": arm, "total_s": total_s,
                "requests": len(rows), "cached_tokens": sum(r["cached_tokens"] for r in rows),
                "telemetry": telem,
            })
            print(f"[extra {suite_name} rep {rep:02d}] {arm:14s}: {total_s:.3f}s | cached={sum(r['cached_tokens'] for r in rows)}", flush=True)


def run_fig5_llama_lru(device: int, reps: int, resume: bool):
    suite_name = "fig5-llama-1024-c64"
    spec = importlib.util.spec_from_file_location("local_fig5_run", ROOT / "experiments/active-hmm/paper-matched/fig5/run.py")
    fig5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig5)
    flows = fig5.load()
    role_order = rb.read_json(ROOT / "experiments/active-hmm/paper-matched/fig5-c64/measured/frozen-model.json")["warmup_role_order"]
    templates = {role: tokens for flow in flows for role, tokens in flow["agents"].items()}

    arm = "hicache-lru"
    for rep in range(1, reps + 1):
        out_dir = OUT_ROOT / suite_name / f"rep-{rep:02d}" / arm
        sum_path = out_dir / "summary.json"
        if resume and sum_path.exists():
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        tree, mode, extra = arm_launch_args(suite_name, arm)
        with rb.launch_service(
            tree=tree, model_name="Meta-Llama-3.1-8B", mode=mode, device=device,
            ctx=2048, gpu_slots=32768, host_gb=60,
            max_running=16, cg_max_bs=16, cg_bs=16, extra_flags=extra,
            out_dir=out_dir, mem_fraction="0.94", disable_overlap=False, chunked_prefill=256,
        ) as (url, http, cfg, rev):
            for role in role_order:
                for rpt in range(2):
                    rb.post_generate(http, url, templates[role], role, 1, rid=f"warm-{rpt}-{role}")
            start_off = (out_dir / "server.log").stat().st_size
            start_gate, lock = threading.Event(), threading.Lock()
            ready = threading.Barrier(65, timeout=120)
            rows = []

            def lane(i):
                owner = f"fig5-heldout-w{i}-r1"
                with fig5.client() as c_http:
                    ready.wait()
                    start_gate.wait()
                    flow = flows[i]
                    for j, step in enumerate(flow["runs"][1]):
                        role = step["agent"]
                        ids = flow["agents"][role] + step["suffix"]
                        res = rb.post_generate(c_http, url, ids, role, 256, rid=f"{owner}-s{j}")
                        with lock:
                            rows.append({
                                "rid": f"{owner}-s{j}", "agent": role,
                                "output_ids": res["output_ids"],
                                "cached_tokens": res["meta_info"]["cached_tokens"],
                            })

            with ThreadPoolExecutor(64) as pool:
                tasks = [pool.submit(lane, i) for i in range(64)]
                ready.wait()
                t0 = time.perf_counter()
                start_gate.set()
                for t in tasks:
                    t.result()
                elapsed = time.perf_counter() - t0

        ia = rb.read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
        telem = rb.parse_server_telemetry(out_dir / "server.log", start_off, ia, rows)
        rb.write_json(sum_path, {
            "suite": suite_name, "rep": rep, "arm": arm, "total_s": elapsed,
            "requests": len(rows), "cached_tokens": sum(r["cached_tokens"] for r in rows),
            "telemetry": telem,
        })
        print(f"[extra {suite_name} rep {rep:02d}] {arm:14s}: {elapsed:.3f}s | cached={sum(r['cached_tokens'] for r in rows)}", flush=True)


def run_fig5_qwen32b_lru(profile_name: str, host_gb: int, max_running: int, max_total_tokens: int, device: int, resume: bool):
    """Run pure SGLang HiCache-LRU on Qwen2.5-32B Fig.5 concurrent suites (exact match to run_qwen_fig5_h100.py)."""
    arm = "hicache-lru"
    out_dir = OUT_ROOT / profile_name / "rep-01" / arm
    sum_path = out_dir / "summary.json"
    if resume and sum_path.exists():
        return
    out_dir.mkdir(parents=True, exist_ok=True)

    fig5_dir = ROOT / "experiments/active-hmm/paper-matched/fig5"
    sys.path.insert(0, str(fig5_dir))
    spec = importlib.util.spec_from_file_location("fig5_q32", fig5_dir / "run.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)

    manifest = json.loads((ROOT / "datasets/synthetic/manifest.json").read_text())
    desc = next(x for x in manifest if x["profile"] == profile_name)
    with gzip.open(ROOT / "datasets/synthetic" / desc["file"], "rt") as s:
        flows = [json.loads(l) for l in s if l.strip()]
    lanes = desc["workflows"]
    ctx = desc["fixed_tokens"] + desc["dynamic_tokens"] + desc["new_tokens"] + 64

    tree = ROOT / "runtime/kvflow-opt-hsmm"
    if not tree.is_dir():
        tree = rb.AUDITED_TREE
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--host", "127.0.0.1", "--port", str(port),
        "--model-path", str(ROOT / "models/Qwen2.5-32B"),
        "--dtype", "bfloat16",
        "--context-length", str(ctx),
        "--max-total-tokens", str(max_total_tokens),
        "--max-running-requests", str(max_running),
        "--chunked-prefill-size", "1024",
        "--random-seed", "2025",
        "--mem-fraction-static", "0.90",
        "--skip-server-warmup",
        "--attention-backend", "triton",
        "--prefill-attention-backend", "triton",
        "--decode-attention-backend", "flashinfer",
        "--sampling-backend", "pytorch",
        "--grammar-backend", "none",
        "--log-level", "info",
        "--cuda-graph-max-bs", str(max_running),
        "--enable-hierarchical-cache",
        "--hicache-size", str(host_gb),
        "--hicache-write-policy", "write_through",
        "--disable-prefetch",
    ]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), HF_HUB_OFFLINE="1",
               PYTHONPATH=f"{tree}/python:{tree}:" + os.environ.get("PYTHONPATH", ""))
    url = f"http://127.0.0.1:{port}"
    http = requests.Session()
    http.trust_env = False

    with (out_dir / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            t_start = time.monotonic()
            while time.monotonic() - t_start < 360:
                if proc.poll() is not None:
                    raise RuntimeError(f"32B server exited {proc.returncode}: {out_dir}/server.log")
                try:
                    if http.get(url + "/get_server_info", timeout=3).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Timeout starting 32B server for {profile_name}")

            def replay(ri: int):
                gen_limit = 1 if ri == 0 else desc["new_tokens"]
                gate = threading.Event()
                ready = threading.Barrier(lanes + 1, timeout=180)
                lock, rows = threading.Lock(), []

                def worker(i):
                    owner = f"{profile_name}-r{ri}-w{i}"
                    with fig.client() as c_http:
                        ready.wait()
                        gate.wait()
                        flow = flows[i]
                        for j, step in enumerate(flow["runs"][ri]):
                            role = step["agent"]
                            tokens = flow["agents"][role] + step["suffix"]
                            row = fig.generate(c_http, url, tokens, role, gen_limit, f"{owner}-s{j}", None)
                            with lock:
                                rows.append(row)

                with ThreadPoolExecutor(lanes) as pool:
                    futs = [pool.submit(worker, i) for i in range(lanes)]
                    ready.wait()
                    t0 = time.perf_counter()
                    gate.set()
                    for f in futs:
                        f.result()
                    return time.perf_counter() - t0, rows

            # Match exact warmup sequence: calibration pass -> 2x template warmup -> heldout pass
            _, cal_rows = replay(0)
            templates = {role: tok for fl in flows for role, tok in fl["agents"].items()}
            for r in cal_rows:
                role = r["agent"]
                for rep_w in range(2):
                    fig.generate(http, url, templates[role], role, 1, f"warm-{rep_w}-{role}")
            elapsed, held_rows = replay(1)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            time.sleep(2)

    cached_toks = sum(r["cached_tokens"] for r in held_rows)
    rb.write_json(sum_path, {
        "suite": profile_name, "rep": 1, "arm": arm, "total_s": elapsed,
        "requests": len(held_rows), "cached_tokens": cached_toks,
        "generated_tokens": sum(len(r["output_ids"]) for r in held_rows),
    })
    print(f"[extra {profile_name} rep 01] {arm:14s}: {elapsed:.3f}s | cached={cached_toks}", flush=True)


def write_report():
    lines = ["# Extra Baselines Report (`HiCache-LRU` & Online `Markov-1`)", ""]
    lines.append("| Suite | Arm | n | Mean ± SD (s) | Mean Cached Tokens |")
    lines.append("| :--- | :--- | ---: | ---: | ---: |")
    out = {}
    if OUT_ROOT.exists():
        for sdir in sorted(OUT_ROOT.iterdir()):
            if not sdir.is_dir():
                continue
            by_arm = {}
            for p in sorted(sdir.glob("rep-*/**/summary.json")):
                s = json.loads(p.read_text())
                by_arm.setdefault(s["arm"], []).append(s)
            out[sdir.name] = {}
            for arm, items in sorted(by_arm.items()):
                vals = [x["total_s"] for x in items]
                m = statistics.mean(vals)
                sd = statistics.stdev(vals) if len(vals) > 1 else 0.0
                ct = statistics.mean([x.get("cached_tokens", 0) for x in items])
                lines.append(f"| `{sdir.name}` | `{arm}` | {len(vals)} | {m:.3f} ± {sd:.3f} | {ct:.0f} |")
                out[sdir.name][arm] = {"n": len(vals), "mean_s": m, "sd_s": sd, "mean_cached_tokens": ct}
    md = HERE / "EXTRA_BASELINES_REPORT.md"
    js = HERE / "extra_baselines_summary.json"
    md.write_text("\n".join(lines) + "\n")
    js.write_text(json.dumps(out, indent=2) + "\n")
    print(md.read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--reps", type=int, default=3, help="Reps for 8B suites (default: 3)")
    p.add_argument("--suites", nargs="+", default=["all"], choices=["all"] + ALL_SUITES)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--report-only", action="store_true")
    args = p.parse_args()

    suites = ALL_SUITES if "all" in args.suites else args.suites
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    if not args.report_only:
        if "nat-peer-qwen3-c32" in suites:
            run_nat_peer_c32(args.device, args.reps, args.resume)
        if "nat-qwen3-b4-4096-64" in suites:
            run_b1_natural("nat-qwen3-b4-4096-64", ["hicache-lru", "markov1-std"], args.device, args.reps, args.resume)
        if "nat-qwen3-b4-8192-32" in suites:
            run_b1_natural("nat-qwen3-b4-8192-32", ["hicache-lru"], args.device, args.reps, args.resume)
        if "fig5-llama-1024-c64" in suites:
            run_fig5_llama_lru(args.device, args.reps, args.resume)
        if "fig5-qwen-1024-c10" in suites:
            run_fig5_qwen32b_lru("fig5-qwen-1024-c10", host_gb=32, max_running=10, max_total_tokens=20000, device=args.device, resume=args.resume)
        if "fig5-qwen-512-c20" in suites:
            run_fig5_qwen32b_lru("fig5-qwen-512-c20", host_gb=36, max_running=20, max_total_tokens=28000, device=args.device, resume=args.resume)
    write_report()


if __name__ == "__main__":
    main()
