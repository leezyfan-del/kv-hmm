"""Run interleaved 10-repetition audited benchmarks with CUDA Graph ON across GPU 0 and GPU 1."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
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
WORKLOAD_DIR = HERE / "workloads"
MODEL_DIR = HERE / "models"
RUNS_DIR = HERE / "runs"

RAW_BASE_TREE = ROOT / "runtime/kvflow-ab-baseline"
REPAIRED_TREE = ROOT / "runtime/kvflow-repaired-baseline"
AUDITED_TREE = ROOT / "runtime/kvflow-hsmm-audited"

sys.path.insert(0, str(HERE))
import metrics

sys.path.insert(0, str(ROOT / "scripts"))
from bench_active_hmm import update_graph

DECODE_LOG_RE = re.compile(r"Decode batch\. #running-req: (\d+).*?cuda graph: (True|False)")
PREFILL_LOG_RE = re.compile(r"Prefill batch\. #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_ids(ids: list[int]) -> str:
    return sha256_bytes(json.dumps(ids).encode("utf-8"))


def write_json(path: Path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def read_json(path: Path):
    return json.loads(path.read_text())


def git_clean_rev(tree: Path) -> str:
    dirty = subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain"], text=True).strip()
    if dirty:
        raise RuntimeError(f"Dirty git worktree {tree}:\n{dirty}")
    return subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip()


def arm_config(suite_name: str, arm: str, rs_meta: dict | None = None):
    """Map (suite, arm) -> (tree, base_mode, extra_flags, max_running, cg_max_bs)."""
    if arm == "raw-kvflow-std":
        tree = RAW_BASE_TREE
        mode = "kvflow"
    elif arm.startswith("kvflow-repaired"):
        tree = REPAIRED_TREE
        mode = "kvflow"
    elif arm.startswith("hmm"):
        tree = AUDITED_TREE
        mode = "kvflow"
    elif arm == "gpu-std":
        tree = AUDITED_TREE
        mode = "gpu"
    else:
        raise ValueError(f"Unknown arm: {arm}")

    extra = ["--hicache-wait-metrics"] if tree in (REPAIRED_TREE, AUDITED_TREE) else []
    if arm.startswith("hmm"):
        if suite_name in ("nat-qwen3-b4-8192-12", "nat-qwen3-b4-8192-32", "nat-qwen3-b4-4096-64", "nat-peer-qwen3-c32"):
            hmm_file = MODEL_DIR / suite_name / "agent_hmm.json"
        elif suite_name == "fig4-8192-32-b2":
            hmm_file = ROOT / "experiments/active-hmm/paper-matched/fig4/training/b2.model.json"
        elif suite_name == "fig5-llama-1024-c64":
            hmm_file = ROOT / "experiments/active-hmm/paper-matched/fig5-c64/measured/model.json"
        elif suite_name == "fig7-128":
            hmm_file = ROOT / "experiments/active-hmm/paper-matched/fig7-128/runs/agent-hmm.json"
        else:
            raise ValueError(suite_name)
        extra += ["--hmm-cache-model", str(hmm_file), "--hmm-cache-prefix-lookahead"]
        if suite_name != "fig5-llama-1024-c64":
            extra.append("--hmm-cache-host-lookahead")

    if arm.endswith("-pld"):
        w = 8 if suite_name.startswith("nat-") else 31
        extra += ["--verified-repeat-tokens", str(w), "--verified-repeat-gate", "pld"]
    elif arm.endswith("-adaptive"):
        extra += ["--verified-repeat-tokens", "31", "--verified-repeat-gate", "adaptive"]
    elif arm.endswith("-rolespec"):
        rs_file = MODEL_DIR / suite_name / "rolespec.json"
        w = int(rs_meta["selected_width"])
        extra += ["--verified-repeat-tokens", str(w), "--verified-repeat-gate", "rolespec", "--role-spec-model", str(rs_file)]

    return tree, mode, extra


@contextmanager
def launch_service(
    *,
    tree: Path,
    model_name: str,
    mode: str,
    device: int,
    ctx: int,
    gpu_slots: int,
    host_gb: int,
    max_running: int,
    cg_max_bs: int,
    extra_flags: list[str],
    out_dir: Path,
    mem_fraction: str = "0.90",
    cg_bs: int | None = None,
    disable_overlap: bool = True,
    chunked_prefill: int = 1024,
):
    rev = git_clean_rev(tree)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(device),
        KVFLOW_PORT=str(port),
        KVFLOW_CONTEXT=str(ctx),
        KVFLOW_TOKENS=str(gpu_slots),
        KVFLOW_HOST_GIB=str(host_gb),
        KVFLOW_LOG_LEVEL="info",
        KVFLOW_ENABLE_CUDA_GRAPH="1",
        KVFLOW_CUDA_GRAPH_MAX_BS=str(cg_max_bs),
        PYTHONPATH=f"{tree}/python:{tree}:" + os.environ.get("PYTHONPATH", ""),
        TOKENIZERS_PARALLELISM="false",
    )
    cmd = [
        str(ROOT / "scripts/serve.sh"),
        model_name,
        mode,
        "--mem-fraction-static",
        mem_fraction,
        "--max-running-requests",
        str(max_running),
        "--chunked-prefill-size",
        str(chunked_prefill),
        "--decode-log-interval",
        "1",
    ]
    if disable_overlap:
        cmd.append("--disable-overlap-schedule")
    if cg_bs is not None:
        cmd += ["--cuda-graph-bs", str(cg_bs)]
    cmd += list(extra_flags)
    url = f"http://127.0.0.1:{port}"
    write_json(
        out_dir / "launch-spec.json",
        {
            "source_tree": str(tree),
            "source_commit": rev,
            "model": model_name,
            "mode": mode,
            "device": device,
            "ctx": ctx,
            "gpu_slots": gpu_slots,
            "host_gb": host_gb if mode != "gpu" else 0,
            "max_running": max_running,
            "cuda_graph_max_bs": cg_max_bs,
            "command": cmd,
        },
    )
    with (out_dir / "server.log").open("w") as log_f, requests.Session() as http:
        http.trust_env = False
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 240
            cfg = None
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited {proc.returncode}: {out_dir / 'server.log'}")
                try:
                    r = http.get(url + "/get_server_info", timeout=3)
                    if r.ok:
                        cfg = r.json()
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Server startup timeout: {out_dir}")

            assert cfg["disable_cuda_graph"] is False, f"AUDIT VIOLATION: disable_cuda_graph={cfg['disable_cuda_graph']}"
            assert cfg["max_total_tokens"] == gpu_slots
            assert cfg["max_running_requests"] == max_running
            write_json(out_dir / "server-config.json", cfg)
            yield url, http, cfg, rev
            try:
                after = http.get(url + "/get_server_info", timeout=30).json()
                st = after.get("internal_states", {})
                if isinstance(st, list):
                    st = st[0] if st and isinstance(st[0], dict) else {}
                write_json(out_dir / "internal-after.json", st)
            except Exception:
                pass
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def parse_server_telemetry(log_path: Path, start_offset: int, internal_after: dict | list, rows: list[dict]):
    if isinstance(internal_after, list):
        internal_after = internal_after[0] if internal_after and isinstance(internal_after[0], dict) else {}
    elif not isinstance(internal_after, dict):
        internal_after = {}
    with log_path.open("rb") as f:
        full = f.read().decode(errors="replace")
    measured = full[start_offset:]
    decs = Counter((int(n), m) for n, m in DECODE_LOG_RE.findall(measured))
    pfs = [tuple(map(int, x)) for x in PREFILL_LOG_RE.findall(measured)]
    cg_true = sum(v for (_, m), v in decs.items() if m == "True")
    cg_false = sum(v for (_, m), v in decs.items() if m == "False")
    wait_m = internal_after.get("hicache_wait_metrics") or {}
    hmm_m = internal_after.get("hmm_cache_stats") or {}
    ver_m = internal_after.get("verified_decode_stats") or {}
    v_batches = ver_m.get("verified_batches", 0)
    extra_toks = ver_m.get("extra_tokens", 0)
    return {
        "capture_cuda_graph_seen": "Capture cuda graph" in full,
        "cuda_graph_decode_samples": cg_true,
        "eager_decode_samples": cg_false,
        "prefill_batches": len(pfs),
        "retraction_log_entries": len(re.findall(r"Retract requests", measured)),
        "cached_tokens_total": sum(r.get("cached_tokens", 0) for r in rows),
        "hicache_wait_intervals": wait_m.get("wait_intervals", 0),
        "hicache_wait_ms": wait_m.get("wait_ns", 0) / 1e6,
        "h2d_prefetch_tokens": hmm_m.get("prefetch_tokens", 0),
        "hmm_prefetches": hmm_m.get("prefetches", 0),
        "hmm_queued_prefetches": hmm_m.get("queued_prefetches", 0),
        "hmm_bounded_admissions": hmm_m.get("bounded_admissions", 0),
        "verified_batches": v_batches,
        "proposed_tokens": ver_m.get("proposed_tokens", 0),
        "extra_tokens": extra_toks,
        "no_free_slots": ver_m.get("no_free_slots", 0),
        "serial_rechecks": ver_m.get("serial_rechecks", 0),
        "serial_refreshes": ver_m.get("serial_refreshes", 0),
        "accepted_draft_tokens_per_verify": (extra_toks / v_batches) if v_batches else 0.0,
    }


def post_generate(http: requests.Session, url: str, ids: list[int], role: str, max_new: int, **extra):
    r = http.post(
        url + "/generate",
        json={
            "input_ids": ids,
            "agent_id": role,
            "sampling_params": {"temperature": 0, "ignore_eos": True, "max_new_tokens": max_new},
            **extra,
        },
        timeout=300,
    )
    r.raise_for_status()
    res = r.json()
    meta = res["meta_info"]
    assert meta["prompt_tokens"] == len(ids)
    assert meta["completion_tokens"] == len(res["output_ids"]) == max_new
    assert meta["finish_reason"]["type"] == "length"
    return res


def run_b1_natural_suite(suite_name: str, device: int, reps: int, resume: bool, val_only: bool = False):
    manifest = read_json(WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    full_path = WORKLOAD_DIR / (info["trainval_file"] if val_only else info["full_file"])
    raw = full_path.read_bytes()
    expected_sha = info["trainval_sha256"] if val_only else info["full_sha256"]
    assert sha256_bytes(raw) == expected_sha
    suite = json.loads(gzip.decompress(raw))

    rs_meta = read_json(MODEL_DIR / suite_name / "rolespec.json")
    assert rs_meta["metadata"]["test_files_read"] is False

    agents = suite["agents"]
    stages = suite["stages"]
    test_runs = suite["splits"]["val"] if val_only else suite["splits"]["test"]
    ctx = suite["context"]
    gpu_slots = 3 * ctx
    host_gb = 18 if suite["fixed_tokens"] == 8192 else 10
    max_new = suite["max_new_tokens"]

    arms = (
        ["kvflow-repaired-std", "hmm-std"]
        if val_only
        else [
            "gpu-std",
            "kvflow-repaired-std",
            "hmm-std",
            "kvflow-repaired-pld",
            "hmm-pld",
            "kvflow-repaired-rolespec",
            "hmm-rolespec",
        ]
    )
    suite_dir = RUNS_DIR / (f"{suite_name}-val-check" if val_only else suite_name)
    suite_dir.mkdir(parents=True, exist_ok=True)

    # Isolated crash/behavior check for raw 1224da8 on 8192-32 without breaking the suite
    if not val_only and suite_name == "nat-qwen3-b4-8192-32":
        raw_chk = suite_dir / "raw-kvflow-check.json"
        if not (resume and raw_chk.exists()):
            raw_dir = suite_dir / "raw-kvflow-check"
            raw_dir.mkdir(parents=True, exist_ok=True)
            try:
                tree, mode, extra = arm_config(suite_name, "raw-kvflow-std", rs_meta)
                with launch_service(
                    tree=tree, model_name="Qwen3-8B", mode=mode, device=device, ctx=ctx,
                    gpu_slots=gpu_slots, host_gb=host_gb, max_running=32, cg_max_bs=32,
                    extra_flags=extra, out_dir=raw_dir, mem_fraction="0.90", disable_overlap=True,
                ) as (url, http, cfg, rev):
                    for role, p_ids in sorted(agents.items()):
                        for w_i in range(2):
                            post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")
                    rows = []
                    round_latencies = []
                    updates = 0
                    for r_idx, steps in enumerate(test_runs):
                        t0 = time.perf_counter()
                        for s_idx, step in enumerate(steps):
                            role = step["agent"]
                            ids = agents[role] + step["suffix"]
                            update_graph(http, url, stages, s_idx, role, updates)
                            updates += 1
                            res = post_generate(http, url, ids, role, max_new, rid=f"raw-r{r_idx+1}-s{s_idx}")
                            rows.append({"rid": f"raw-r{r_idx+1}-s{s_idx}", "output_ids": res["output_ids"], "finish_reason": res["meta_info"]["finish_reason"]})
                        round_latencies.append(time.perf_counter() - t0)
                write_json(raw_chk, {"status": "completed", "total_s": sum(round_latencies), "requests": len(rows)})
            except Exception as e:
                write_json(raw_chk, {"status": "crashed", "error": str(e)})

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))

        rep_rows = {}
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                rep_rows[arm] = [json.loads(l) for l in (out_dir / "requests.jsonl").read_text().splitlines()]
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_config(suite_name, arm, rs_meta)
            is_kvflow = arm.startswith("kvflow") or arm == "raw-kvflow-std"
            is_hmm = arm.startswith("hmm")

            with launch_service(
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
                # Warmup 2 requests per role
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")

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
                            if is_kvflow:
                                update_graph(http, url, stages, s_idx, role, updates)
                                updates += 1
                            ex = {"rid": rid}
                            if is_hmm:
                                ex["workflow_id"] = wid
                            res = post_generate(http, url, ids, role, max_new, **ex)
                            row = {
                                "round": r_idx + 1,
                                "stage": s_idx,
                                "rid": rid,
                                "agent": role,
                                "prompt_sha256": step["prompt_sha256"],
                                "prompt_tokens": len(ids),
                                "output_ids": res["output_ids"],
                                "finish_reason": res["meta_info"]["finish_reason"],
                                "cached_tokens": res["meta_info"]["cached_tokens"],
                            }
                            rows.append(row)
                            req_f.write(json.dumps(row) + "\n")
                        round_latencies.append(time.perf_counter() - t0)

            internal_after = read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            assert telem["capture_cuda_graph_seen"], f"CUDA graph capture missing in {out_dir}"
            nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in rows])
            summary = {
                "suite": suite_name,
                "rep": rep,
                "arm": arm,
                "source_tree": str(tree),
                "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": sum(round_latencies),
                "round_latencies_s": round_latencies,
                "requests": len(rows),
                "generated_tokens": sum(len(r["output_ids"]) for r in rows),
                "non_degeneracy": nd,
                "telemetry": telem,
            }
            write_json(sum_path, summary)
            rep_rows[arm] = rows
            print(f"[{suite_name} rep {rep:02d}] {arm}: {summary['total_s']:.3f}s | collapse={nd['periodic_collapse_rate']:.3f} | uniq={nd['mean_unique_token_ratio']:.3f}", flush=True)

        # Verify 100/100 exact parity against reference arm within this rep
        ref_arm = "gpu-std" if "gpu-std" in rep_rows else arms[0]
        ref = rep_rows[ref_arm]
        expected_n = len(ref)
        parity_report = {}
        for arm, rows in rep_rows.items():
            p = metrics.verify_token_parity(ref, rows)
            assert p["exact_requests"] == expected_n, f"Parity failed for {suite_name} rep {rep} {arm}: {p}"
            parity_report[arm] = p
        write_json(suite_dir / f"rep-{rep:02d}" / "parity.json", parity_report)


def run_fig4_control(device: int, reps: int, resume: bool):
    suite_name = "fig4-8192-32-b2"
    here_fig4 = ROOT / "experiments/active-hmm/paper-matched/fig4"
    sys.path.insert(0, str(here_fig4))
    from run import load_profile
    profile, agents, stages, prepared, _ = load_profile(suite_name)
    ctx = profile["fixed_tokens"] + profile["dynamic_tokens"] + profile["new_tokens"] + 32
    gpu_slots = 3 * ctx
    host_gb = 12

    arms = [
        "gpu-std",
        "kvflow-repaired-std",
        "hmm-std",
        "kvflow-repaired-pld",
        "hmm-pld",
        "kvflow-repaired-adaptive",
        "hmm-adaptive",
    ]
    suite_dir = RUNS_DIR / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        rep_rows = {}
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                rep_rows[arm] = [json.loads(l) for l in (out_dir / "requests.jsonl").read_text().splitlines()]
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_config(suite_name, arm)
            is_kvflow = arm.startswith("kvflow")
            is_hmm = arm.startswith("hmm")
            with launch_service(
                tree=tree,
                model_name="Meta-Llama-3.1-8B",
                mode=mode,
                device=device,
                ctx=ctx,
                gpu_slots=gpu_slots,
                host_gb=host_gb,
                max_running=32,
                cg_max_bs=32,
                extra_flags=extra,
                out_dir=out_dir,
                mem_fraction="0.94",
                disable_overlap=True,
            ) as (url, http, cfg, rev):
                for role, p_ids in sorted(agents.items()):
                    for w_i in range(2):
                        post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")
                start_off = (out_dir / "server.log").stat().st_size
                rows = []
                round_latencies = []
                updates = 0
                with (out_dir / "requests.jsonl").open("w") as req_f:
                    for ri, steps in enumerate(prepared):
                        wid = f"{suite_name}-inv-{ri+1}"
                        t0 = time.perf_counter()
                        for si, (role, ids, digest) in enumerate(steps):
                            rid = f"{wid}-s{si+1}"
                            if is_kvflow:
                                update_graph(http, url, stages, si, role, updates)
                                updates += 1
                            ex = {"rid": rid}
                            if is_hmm:
                                ex["workflow_id"] = wid
                            res = post_generate(http, url, ids, role, profile["new_tokens"], **ex)
                            row = {
                                "round": ri + 1,
                                "stage": si,
                                "rid": rid,
                                "agent": role,
                                "prompt_sha256": digest,
                                "prompt_tokens": len(ids),
                                "output_ids": res["output_ids"],
                                "finish_reason": res["meta_info"]["finish_reason"],
                                "cached_tokens": res["meta_info"]["cached_tokens"],
                            }
                            rows.append(row)
                            req_f.write(json.dumps(row) + "\n")
                        round_latencies.append(time.perf_counter() - t0)

            internal_after = read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            assert telem["capture_cuda_graph_seen"]
            nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in rows])
            summary = {
                "suite": suite_name,
                "rep": rep,
                "arm": arm,
                "source_tree": str(tree),
                "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": sum(round_latencies),
                "round_latencies_s": round_latencies,
                "requests": len(rows),
                "generated_tokens": sum(len(r["output_ids"]) for r in rows),
                "non_degeneracy": nd,
                "telemetry": telem,
            }
            write_json(sum_path, summary)
            rep_rows[arm] = rows
            print(f"[{suite_name} rep {rep:02d}] {arm}: {summary['total_s']:.3f}s | collapse={nd['periodic_collapse_rate']:.3f}", flush=True)

        ref = rep_rows["gpu-std"]
        parity_report = {}
        for arm, rows in rep_rows.items():
            p = metrics.verify_token_parity(ref, rows)
            assert p["exact_requests"] == 100, f"Parity failed {suite_name} rep {rep} {arm}: {p}"
            parity_report[arm] = p
        write_json(suite_dir / f"rep-{rep:02d}" / "parity.json", parity_report)


def run_fig5_c64(device: int, reps: int, resume: bool):
    suite_name = "fig5-llama-1024-c64"
    spec = importlib.util.spec_from_file_location("local_fig5_run", ROOT / "experiments/active-hmm/paper-matched/fig5/run.py")
    fig5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig5)
    flows = fig5.load()
    role_order = read_json(ROOT / "experiments/active-hmm/paper-matched/fig5-c64/measured/frozen-model.json")["warmup_role_order"]
    templates = {role: tokens for flow in flows for role, tokens in flow["agents"].items()}

    suite_dir = RUNS_DIR / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    arms = ["gpu-std", "kvflow-repaired-std", "hmm-std"]

    def run_one_fig5_arm(arm: str, out_dir: Path, rep: int):
        tree, mode, extra = arm_config(suite_name, arm)
        is_kvflow = arm.startswith("kvflow") or arm == "raw-kvflow-std"
        with launch_service(
            tree=tree,
            model_name="Meta-Llama-3.1-8B",
            mode=mode,
            device=device,
            ctx=2048,
            gpu_slots=32768,
            host_gb=96,
            max_running=16,
            cg_max_bs=16,
            cg_bs=16,
            extra_flags=extra,
            out_dir=out_dir,
            mem_fraction="0.94",
            disable_overlap=False,
            chunked_prefill=256,
        ) as (url, http, cfg, rev):
            # Template warmup (2x per role = 1280 reqs)
            for role in role_order:
                for rpt in range(2):
                    post_generate(http, url, templates[role], role, 1, rid=f"warm-{rpt}-{role}")

            start_off = (out_dir / "server.log").stat().st_size
            start_gate = threading.Event()
            cancel = threading.Event()
            lock = threading.Lock()
            ready = threading.Barrier(65, timeout=120)
            graph = fig5.CurrentGraph(url, flows, active=is_kvflow)
            rows = []
            clocks = []
            begin = 0.0
            with (out_dir / "requests.jsonl").open("w", buffering=1) as req_f:
                def lane(i):
                    owner = f"fig5-heldout-w{i}-r1"
                    with fig5.client() as c_http:
                        ready.wait()
                        start_gate.wait()
                        if cancel.is_set():
                            return
                        release = time.perf_counter() - begin
                        flow = flows[i]
                        end = release
                        for j, step in enumerate(flow["runs"][1]):
                            if cancel.is_set():
                                return
                            if j:
                                graph.update(c_http, i, j)
                            role = step["agent"]
                            ids = flow["agents"][role] + step["suffix"]
                            res = post_generate(c_http, url, ids, role, 256, rid=f"{owner}-s{j}", workflow_id=owner)
                            end = time.perf_counter() - begin
                            row = {
                                "workflow": i,
                                "stage": j,
                                "rid": f"{owner}-s{j}",
                                "agent": role,
                                "prompt_sha256": sha256_ids(ids),
                                "output_ids": res["output_ids"],
                                "finish_reason": res["meta_info"]["finish_reason"],
                                "cached_tokens": res["meta_info"]["cached_tokens"],
                            }
                            with lock:
                                rows.append(row)
                                req_f.write(json.dumps(row) + "\n")
                        clocks.append(end)
                        graph.update(c_http, i, 10)

                with ThreadPoolExecutor(64) as pool, fig5.client() as g_http:
                    tasks = [pool.submit(lane, i) for i in range(64)]
                    try:
                        ready.wait()
                        begin = time.perf_counter()
                        graph.update(g_http, 0, 0)
                        start_gate.set()
                        for t in tasks:
                            t.result()
                    finally:
                        cancel.set()
                        start_gate.set()
            elapsed = time.perf_counter() - begin

        internal_after = read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
        telem = parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
        assert telem["capture_cuda_graph_seen"]
        assert len(rows) == 640
        return {
            "suite": suite_name,
            "rep": rep,
            "arm": arm,
            "source_tree": str(tree),
            "source_commit": rev,
            "disable_cuda_graph": cfg["disable_cuda_graph"],
            "total_s": elapsed,
            "last_completion_s": max(clocks),
            "mean_workflow_s": statistics.mean(clocks),
            "requests": len(rows),
            "generated_tokens": sum(len(r["output_ids"]) for r in rows),
            "telemetry": telem,
        }

    # Check raw-kvflow-std (1224da8) once on rep 1 without failing suite if it crashes
    raw_check_path = suite_dir / "raw-kvflow-check.json"
    if not (resume and raw_check_path.exists()):
        raw_dir = suite_dir / "raw-kvflow-check"
        raw_dir.mkdir(parents=True, exist_ok=True)
        try:
            res = run_one_fig5_arm("raw-kvflow-std", raw_dir, 1)
            write_json(raw_check_path, {"status": "completed", "result": res})
        except Exception as e:
            write_json(raw_check_path, {"status": "crashed", "error": str(e)})
            print(f"[fig5 raw-kvflow-std check] Crashed as expected: {e}", flush=True)

    # 40-request B=1 deterministic parity proof (first 4 workflows x 10 stages)
    parity_dir = suite_dir / "b1-parity-40"
    if not (resume and (parity_dir / "parity.json").exists()):
        b1_rows = {}
        for arm in arms:
            adir = parity_dir / arm
            adir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_config(suite_name, arm)
            with launch_service(
                tree=tree,
                model_name="Meta-Llama-3.1-8B",
                mode=mode,
                device=device,
                ctx=2048,
                gpu_slots=32768,
                host_gb=96,
                max_running=16,
                cg_max_bs=16,
                cg_bs=16,
                extra_flags=extra,
                out_dir=adir,
                mem_fraction="0.94",
                disable_overlap=True,
                chunked_prefill=256,
            ) as (url, http, cfg, rev):
                rows = []
                for wi in range(4):
                    flow = flows[wi]
                    owner = f"fig5-b1-w{wi}"
                    for sj, step in enumerate(flow["runs"][1]):
                        role = step["agent"]
                        ids = flow["agents"][role] + step["suffix"]
                        res = post_generate(http, url, ids, role, 256, rid=f"{owner}-s{sj}", workflow_id=owner)
                        rows.append({
                            "rid": f"{owner}-s{sj}",
                            "prompt_sha256": sha256_ids(ids),
                            "output_ids": res["output_ids"],
                            "finish_reason": res["meta_info"]["finish_reason"],
                        })
                b1_rows[arm] = rows
        p_rep = {arm: metrics.verify_token_parity(b1_rows["gpu-std"], rows) for arm, rows in b1_rows.items()}
        for arm, p in p_rep.items():
            assert p["exact_requests"] == 40, f"Fig5 B=1 parity failed for {arm}: {p}"
        write_json(parity_dir / "parity.json", p_rep)

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            summary = run_one_fig5_arm(arm, out_dir, rep)
            write_json(sum_path, summary)
            print(f"[{suite_name} rep {rep:02d}] {arm}: {summary['total_s']:.3f}s", flush=True)


def run_nat_peer_c32(device: int, reps: int, resume: bool):
    suite_name = "nat-peer-qwen3-c32"
    manifest = read_json(WORKLOAD_DIR / "manifest.json")
    info = manifest["suites"][suite_name]
    raw = (WORKLOAD_DIR / info["full_file"]).read_bytes()
    assert sha256_bytes(raw) == info["full_sha256"]
    suite = json.loads(gzip.decompress(raw))
    agents = suite["agents"]
    test_wfs = suite["splits"]["test"]
    ctx = suite["context"]
    gpu_slots = suite["gpu_slots"]
    host_gb = 8
    max_new = suite["max_new_tokens"]

    sys.path.insert(0, str(ROOT / "experiments/active-hmm/paper-matched/fig7"))
    from replay import GraphFrontier, client as fig7_client

    suite_dir = RUNS_DIR / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    arms = ["gpu-std", "kvflow-repaired-std", "hmm-std"]

    # 32-request B=1 deterministic parity proof (8 workflows x 4 stages = 32 requests)
    parity_dir = suite_dir / "b1-parity-32"
    if not (resume and (parity_dir / "parity.json").exists()):
        b1_rows = {}
        for arm in arms:
            adir = parity_dir / arm
            adir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_config(suite_name, arm)
            with launch_service(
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
                out_dir=adir,
                mem_fraction="0.90",
                disable_overlap=True,
            ) as (url, http, cfg, rev):
                rows = []
                for wf in test_wfs[:8]:
                    wid = wf["workflow_id"]
                    for step in wf["steps"]:
                        role = step["agent"]
                        ids = agents[role] + step["suffix"]
                        res = post_generate(http, url, ids, role, max_new, rid=f"b1-{wid}-s{step['stage']}", workflow_id=wid)
                        rows.append({
                            "rid": f"b1-{wid}-s{step['stage']}",
                            "prompt_sha256": step["prompt_sha256"],
                            "output_ids": res["output_ids"],
                            "finish_reason": res["meta_info"]["finish_reason"],
                        })
                b1_rows[arm] = rows
        p_rep = {arm: metrics.verify_token_parity(b1_rows["gpu-std"], rows) for arm, rows in b1_rows.items()}
        for arm, p in p_rep.items():
            assert p["exact_requests"] == 32, f"nat-peer-c32 B=1 parity failed for {arm}: {p}"
        write_json(parity_dir / "parity.json", p_rep)

    # Note: GraphFrontier expects role list in replay.py; build custom lightweight per-workflow frontier for our 4-role teams
    def make_frontier(url):
        lock = threading.Lock()
        # Each workflow has 4 distinct agent IDs wf["steps"][0..3]["agent"]
        state = {wf["workflow_id"]: [s["agent"] for s in wf["steps"]] for wf in test_wfs}
        cur_step = {wf["workflow_id"]: 0 for wf in test_wfs}
        tick = 0

        def send_update(http, wid, stage_idx):
            nonlocal tick
            with lock:
                cur_step[wid] = stage_idx
                tick += 1
                t_cnt = tick
                agent_data = {}
                groups = {}
                for w_id, roles_list in state.items():
                    s_cur = cur_step[w_id]
                    for idx_r, r_name in enumerate(roles_list):
                        if idx_r >= s_cur:
                            d = idx_r - s_cur
                            if r_name not in agent_data or d < agent_data[r_name]:
                                agent_data[r_name] = d
                for r_name, d in agent_data.items():
                    groups.setdefault(d, []).append(r_name)
                r = http.post(url + "/v1/update", json={"agent_data": agent_data, "timestep_data": groups, "timestep_cnt": t_cnt}, timeout=30)
                r.raise_for_status()

        return send_update

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_config(suite_name, arm)
            is_kvflow = arm.startswith("kvflow")
            is_hmm = arm.startswith("hmm")
            with launch_service(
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
                        post_generate(http, url, p_ids, role, 1, rid=f"warm-{role}-{w_i}")

                start_off = (out_dir / "server.log").stat().st_size
                send_upd = make_frontier(url) if is_kvflow else None
                barrier = threading.Barrier(len(test_wfs) + 1, timeout=120)
                lock = threading.Lock()
                rows = []
                clocks = []
                if is_kvflow:
                    send_upd(http, test_wfs[0]["workflow_id"], 0)

                with (out_dir / "requests.jsonl").open("w", buffering=1) as req_f:
                    def lane(wf):
                        wid = wf["workflow_id"]
                        with fig7_client() as c_http:
                            barrier.wait()
                            t_wf = time.perf_counter()
                            for step in wf["steps"]:
                                if is_kvflow and step["stage"] > 0:
                                    send_upd(c_http, wid, step["stage"])
                                role = step["agent"]
                                ids = agents[role] + step["suffix"]
                                ex = {"rid": f"{wid}-s{step['stage']}"}
                                if is_hmm:
                                    ex["workflow_id"] = wid
                                res = post_generate(c_http, url, ids, role, max_new, **ex)
                                row = {
                                    "workflow_id": wid,
                                    "stage": step["stage"],
                                    "rid": ex["rid"],
                                    "agent": role,
                                    "prompt_sha256": step["prompt_sha256"],
                                    "output_ids": res["output_ids"],
                                    "finish_reason": res["meta_info"]["finish_reason"],
                                    "cached_tokens": res["meta_info"]["cached_tokens"],
                                }
                                with lock:
                                    rows.append(row)
                                    req_f.write(json.dumps(row) + "\n")
                            if is_kvflow:
                                send_upd(c_http, wid, 4)
                            clocks.append(time.perf_counter() - t_wf)

                    with ThreadPoolExecutor(32) as pool:
                        tasks = [pool.submit(lane, wf) for wf in test_wfs]
                        barrier.wait()
                        t0 = time.perf_counter()
                        for t in tasks:
                            t.result()
                        elapsed = time.perf_counter() - t0

            internal_after = read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            assert telem["capture_cuda_graph_seen"]
            nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in rows])
            summary = {
                "suite": suite_name,
                "rep": rep,
                "arm": arm,
                "source_tree": str(tree),
                "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": elapsed,
                "mean_workflow_s": statistics.mean(clocks),
                "requests": len(rows),
                "generated_tokens": sum(len(r["output_ids"]) for r in rows),
                "non_degeneracy": nd,
                "telemetry": telem,
            }
            write_json(sum_path, summary)
            print(f"[{suite_name} rep {rep:02d}] {arm}: {elapsed:.3f}s | collapse={nd['periodic_collapse_rate']:.3f}", flush=True)


def run_fig7_128(device: int, reps: int, resume: bool):
    suite_name = "fig7-128"
    sys.path.insert(0, str(ROOT / "experiments/active-hmm/paper-matched/fig7-128"))
    import workload as fw
    cohort, _, templates, _ = fw.assets()
    tok = fw.tokenizer()
    frozen_path = ROOT / "experiments/active-hmm/paper-matched/fig7-128/runs/captured-inputs.jsonl"
    frozen, _ = fw.read_frozen(frozen_path, cohort, templates, tok)

    suite_dir = RUNS_DIR / suite_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    arms = ["gpu-std", "kvflow-repaired-std", "hmm-std"]

    for rep in range(1, reps + 1):
        order = list(arms) if rep % 2 == 1 else list(reversed(arms))
        for arm in order:
            out_dir = suite_dir / f"rep-{rep:02d}" / arm
            sum_path = out_dir / "summary.json"
            if resume and sum_path.exists():
                continue
            out_dir.mkdir(parents=True, exist_ok=True)
            tree, mode, extra = arm_config(suite_name, arm)
            base_arm = "gpu" if arm == "gpu-std" else ("hmm" if arm == "hmm-std" else "kvflow")
            with launch_service(
                tree=tree,
                model_name="Meta-Llama-3.1-8B",
                mode=mode,
                device=device,
                ctx=fw.CONTEXT,
                gpu_slots=fw.TOKENS,
                host_gb=fw.HOST,
                max_running=128,
                cg_max_bs=128,
                extra_flags=extra,
                out_dir=out_dir,
                mem_fraction="0.94",
                disable_overlap=False,
            ) as (url, http, cfg, rev):
                # Warmup bootstrap matching fig7-128/run.py
                w_res = http.post(url + "/generate", json={"input_ids": [31997, 31999], "agent_id": "bootstrap", "sampling_params": {"max_new_tokens": 1, "temperature": 0}}, timeout=90)
                w_res.raise_for_status()
                start_off = (out_dir / "server.log").stat().st_size
                rows, summary = fw.run_lanes(url, cohort, templates, tok, base_arm, frozen)
                with (out_dir / "requests.jsonl").open("w") as f:
                    for r in rows:
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")

            internal_after = read_json(out_dir / "internal-after.json") if (out_dir / "internal-after.json").exists() else {}
            telem = parse_server_telemetry(out_dir / "server.log", start_off, internal_after, rows)
            assert telem["capture_cuda_graph_seen"]
            out_sum = {
                "suite": suite_name,
                "rep": rep,
                "arm": arm,
                "source_tree": str(tree),
                "source_commit": rev,
                "disable_cuda_graph": cfg["disable_cuda_graph"],
                "total_s": summary["group_makespan_s"],
                "mean_workflow_s": summary.get("mean_workflow_s"),
                "requests": len(rows),
                "generated_tokens": sum(len(r["output_ids"]) for r in rows),
                "telemetry": telem,
            }
            write_json(sum_path, out_sum)
            print(f"[{suite_name} rep {rep:02d}] {arm}: {out_sum['total_s']:.3f}s", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, required=True)
    p.add_argument(
        "--suites",
        nargs="+",
        required=True,
        choices=[
            "nat-qwen3-b4-8192-12",
            "nat-qwen3-b4-8192-32",
            "nat-qwen3-b4-4096-64",
            "nat-peer-qwen3-c32",
            "fig5-llama-1024-c64",
            "fig4-8192-32-b2",
            "fig7-128",
        ],
    )
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--val-check", action="store_true")
    args = p.parse_args()

    for s in args.suites:
        if s in ("nat-qwen3-b4-8192-12", "nat-qwen3-b4-8192-32", "nat-qwen3-b4-4096-64"):
            run_b1_natural_suite(s, args.device, args.reps, args.resume, val_only=args.val_check)
        elif s == "fig4-8192-32-b2":
            run_fig4_control(args.device, args.reps, args.resume)
        elif s == "fig5-llama-1024-c64":
            run_fig5_c64(args.device, args.reps, args.resume)
        elif s == "nat-peer-qwen3-c32":
            run_nat_peer_c32(args.device, args.reps, args.resume)
        elif s == "fig7-128":
            run_fig7_128(args.device, args.reps, args.resume)


if __name__ == "__main__":
    main()
