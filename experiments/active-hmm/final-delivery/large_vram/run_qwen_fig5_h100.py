"""Single-GPU >=80GB (H100 / H200 / A100-80GB, TP=1 PP=1) runner for Qwen2.5-32B suites.

Covers:
  - Figure 4: All 8 Qwen2.5-32B shapes ({4096, 8192} x {32/32, 256/256} x {b1, b2})
  - Figure 5: Qwen 512/20-Task (20 concurrent lanes) & Qwen 1024/10-Task (10 concurrent lanes)
  - Figure 7: Qwen/16-Task reconstructed PEER FinQA (16 concurrent lanes)
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import gzip
import hashlib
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

ROOT = Path(__file__).resolve().parents[4]
ORIGINAL = ROOT / "runtime/kvflow-ab-baseline"
REPAIRED = ROOT / "runtime/kvflow-repaired-baseline"
REPAIRED_REV = "921212422b54869a9f25e2d85abe3769488fceb2"
DATA_DIR = ROOT / "datasets/synthetic"
FIG4_DIR = ROOT / "experiments/active-hmm/paper-matched/fig4"
FIG5_DIR = ROOT / "experiments/active-hmm/paper-matched/fig5"
FIG7_RECON = ROOT / "experiments/active-hmm/paper-matched/fig7-reconstructed"


def sha_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


def archive_partial(folder: Path):
    if folder.is_dir():
        archive = folder.parent / "failed-attempts" / f"{folder.name}-{time.time_ns()}"
        archive.parent.mkdir(exist_ok=True)
        folder.rename(archive)
        print(f"Preserved incomplete attempt at {archive}", flush=True)


@contextmanager
def launch_qwen_tp1(
    arm: str,
    tree: Path,
    rev: str,
    out_dir: Path,
    *,
    context_len: int,
    max_total_tokens: int,
    max_running_requests: int,
    host_gb: int,
    cuda_graph_max_bs: int,
    model_path: Path | None,
    verified_width: int = 0,
    mem_fraction_static: float = 0.90,
    disable_overlap: bool = False,
):
    archive_partial(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    assert not subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain"])
    assert subprocess.check_output(["git", "-C", str(tree), "rev-parse", "HEAD"], text=True).strip() == rev

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    cmd = [
        sys.executable, "-m", "sglang.launch_server",
        "--host", "127.0.0.1", "--port", str(port),
        "--model-path", str(ROOT / "models/Qwen2.5-32B"),
        "--dtype", "bfloat16",
        "--context-length", str(context_len),
        "--max-total-tokens", str(max_total_tokens),
        "--max-running-requests", str(max_running_requests),
        "--chunked-prefill-size", "1024",
        "--random-seed", "2025",
        "--mem-fraction-static", str(mem_fraction_static),
        "--skip-server-warmup",
        "--attention-backend", "triton",
        "--prefill-attention-backend", "triton",
        "--decode-attention-backend", "flashinfer",
        "--sampling-backend", "pytorch",
        "--grammar-backend", "none",
        "--log-level", "info",
    ]
    if cuda_graph_max_bs > 0:
        cmd += ["--cuda-graph-max-bs", str(cuda_graph_max_bs)]
    else:
        cmd += ["--disable-cuda-graph"]

    if arm == "gpu":
        cmd += ["--disable-prefetch"]
    else:
        cmd += [
            "--enable-hierarchical-cache",
            "--hicache-size", str(host_gb),
            "--hicache-write-policy", "write_through",
            "--enable-holding",
            "--evict-pri-level", "4",
            "--load-ahead-step", "1",
            "--disable-lr-pf",
        ]
    if arm.startswith("hmm"):
        assert model_path is not None
        cmd += ["--hmm-cache-model", str(model_path), "--hmm-cache-prefix-lookahead", "--hmm-cache-host-lookahead"]
    if disable_overlap or verified_width > 0:
        cmd.append("--disable-overlap-schedule")
    if verified_width > 0:
        cmd += [
            "--verified-repeat-tokens", str(verified_width),
            "--verified-repeat-gate", "adaptive",
            "--verified-repeat-max-rows", "512",
        ]

    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"),
        HF_HUB_OFFLINE="1",
        PYTHONPATH=f"{tree}/python:{tree}:" + os.environ.get("PYTHONPATH", ""),
    )
    url = f"http://127.0.0.1:{port}"
    http = requests.Session()
    http.trust_env = False
    (out_dir / "launch-spec.json").write_text(json.dumps({
        "arm": arm, "source_tree": str(tree), "source_commit": rev,
        "device": env["CUDA_VISIBLE_DEVICES"], "command": cmd,
        "host_gb": host_gb if arm != "gpu" else 0,
    }, indent=2))
    with (out_dir / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            start = time.monotonic()
            # A cold read of all 17 BF16 shards can exceed six minutes on this node.
            while time.monotonic() - start < 1200:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited {proc.returncode}: {out_dir}/server.log")
                try:
                    if http.get(url + "/get_server_info", timeout=3).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Timeout starting {out_dir}")
            (out_dir / "server-config.json").write_text(
                json.dumps(http.get(url + "/get_server_info", timeout=15).json(), indent=2)
            )
            yield url, http
            (out_dir / "server-final.json").write_text(
                json.dumps(http.get(url + "/get_server_info", timeout=30).json(), indent=2)
            )
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            time.sleep(2)


def raw_cache_failure(folder, expected_requests, slots, host_gb, rev, request_name="requests.jsonl"):
    log = folder / "server.log"
    if not (log.exists() and (folder / "server-config.json").exists()):
        return None
    cfg = json.loads((folder / "server-config.json").read_text())
    launch = json.loads((folder / "launch-spec.json").read_text())
    if (launch["source_commit"], cfg["max_total_tokens"], launch["host_gb"]) != (rev, slots, host_gb):
        return None
    output = log.read_text(errors="replace")
    errors = [line for line in output.splitlines() if line.startswith((
        "AttributeError: 'str' object has no attribute 'hit_cnt'",
        "AssertionError: No space left for only one request",
        "RuntimeError: Prefill out of memory.",
    ))]
    if "Scheduler hit an exception: Traceback" not in output or not errors:
        return None
    req_file = folder / request_name
    n = len(read_jsonl(req_file)) if req_file.exists() else 0
    evidence = dict(arm="kvflow", source_commit=rev, gpu_slots=slots, host_decimal_gb=host_gb,
                    completed_requests=n, planned_requests=expected_requests, error=errors[-1],
                    prefill_allocation_failed="ERROR Prefill out of memory." in output,
                    server_log=str(log.resolve()), request_file=str(req_file.resolve()))
    (folder / "native-failure.json").write_text(json.dumps(evidence, indent=2))
    return evidence


def run_fig4_profile(profile_name: str, out_root: Path, cand: Path, rev: str, *, host_gb: int = 24, capacity_retry: bool = False):
    spec = importlib.util.spec_from_file_location("fig4_replay", FIG4_DIR / "run.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    profile, agents, stages, prepared, source_sha = fig.load_profile(profile_name)
    model = FIG4_DIR / "training" / f"b{profile['branches']}.model.json"
    trained = json.loads(model.read_text())
    assert set(trained["agents"]) == set(agents) and trained["metadata"]["test_files_read"] is False
    base_rev = subprocess.check_output(["git", "-C", str(ORIGINAL), "rev-parse", "HEAD"], text=True).strip()
    primary_dir = out_root / profile_name
    suite_dir = primary_dir
    if capacity_retry:
        failure = json.loads((primary_dir / "kvflow/native-failure.json").read_text())
        assert failure["prefill_allocation_failed"] or failure["error"].startswith("AssertionError: No space left")
        assert host_gb > failure["host_decimal_gb"] and (primary_dir / "gpu/summary.json").is_file()
        suite_dir = primary_dir / f"host-{host_gb}gb"
        suite_dir.mkdir(parents=True, exist_ok=True)
        gpu = suite_dir / "gpu"
        if not gpu.exists():
            gpu.symlink_to((primary_dir / "gpu").resolve(), target_is_directory=True)
        assert gpu.resolve() == (primary_dir / "gpu").resolve()
    args = argparse.Namespace(rounds=profile["rounds"])
    context = profile["fixed_tokens"] + profile["dynamic_tokens"] + profile["new_tokens"] + 32
    # The raw graph exhausted the 10,240-slot PP=3 reference pool at request 81
    # on 4096/256/b2. Use the native Fig.4 replay's three-context pool for this
    # profile and the longer inputs. Each policy in a profile uses the same pool.
    slots = 3 * context if profile_name == "fig4-4096-256-b2" or profile["fixed_tokens"] >= 8192 else 10240
    specs = [
        ("gpu", ORIGINAL, base_rev, "gpu", 0),
        ("kvflow", ORIGINAL, base_rev, "kvflow", 0),
        ("kvflow-repaired", REPAIRED, REPAIRED_REV, "kvflow", 0),
        ("hmm-pure", cand, rev, "hmm", 0),
        ("graph-verified", cand, rev, "kvflow", 63),
        ("hmm-verified", cand, rev, "hmm", 63),
    ]
    results, failures = {}, {}
    for arm, tree, arm_rev, policy, width in specs:
        if arm == "kvflow-repaired" and "kvflow" not in failures:
            continue
        folder = suite_dir / arm
        summary_path = folder / "summary.json"
        if summary_path.exists():
            cfg = json.loads((folder / "server-config.json").read_text())
            launch = json.loads((folder / "launch-spec.json").read_text())
            if (cfg["max_total_tokens"], launch["host_gb"]) != (slots, 0 if arm == "gpu" else host_gb):
                raise ValueError(f"Existing pool configuration differs for {folder}")
        else:
            failure = raw_cache_failure(folder, profile["requests"], slots, host_gb, arm_rev) if arm == "kvflow" else None
            if not failure:
                try:
                    with launch_qwen_tp1(
                        arm, tree, arm_rev, folder, context_len=context, max_total_tokens=slots,
                        max_running_requests=1, host_gb=host_gb, cuda_graph_max_bs=1,
                        model_path=model if policy == "hmm" else None, verified_width=width,
                        disable_overlap=True,
                    ) as (url, _):
                        summary = fig.replay(args, profile, agents, stages, prepared, url, folder, policy)
                        summary.update(arm=arm, source_commit=arm_rev, source_jsonl_sha256=source_sha)
                except (requests.RequestException, RuntimeError, TimeoutError):
                    failure = raw_cache_failure(folder, profile["requests"], slots, host_gb, arm_rev) if arm == "kvflow" else None
                    if not failure:
                        raise
            if failure:
                failures[arm] = failure
                print(f"[{profile_name}] {arm} failed after {failure['completed_requests']}/{failure['planned_requests']} requests: {failure['error']}", flush=True)
                if capacity_retry:
                    break
                continue
            assert summary["requests"] == profile["requests"]
            assert summary["generated_tokens"] == summary["requests"] * profile["new_tokens"]
            summary_path.write_text(json.dumps(summary, indent=2))
            print(f"[{profile_name}] {arm}: {summary['ten_round_series_s']:.3f}s", flush=True)
        results[arm] = json.loads(summary_path.read_text())

    sys.path.insert(0, str(ROOT / "experiments/active-hmm/audit-remediation"))
    from metrics import verify_token_parity
    reference = read_jsonl(suite_dir / "gpu/requests.jsonl")
    times = {arm: summary["ten_round_series_s"] for arm, summary in results.items()}
    comparison = {
        "profile": profile_name, "arms": results, "failures": failures,
        "host_pool_gb": host_gb, "gpu_summary_reference": str((suite_dir / "gpu/summary.json").resolve()),
        "pool_setting": "larger_host" if capacity_retry else "primary",
        "speedups_vs_gpu": {arm: times["gpu"] / t for arm, t in times.items()},
        "speedups_vs_kvflow": {arm: times["kvflow"] / t for arm, t in times.items()} if "kvflow" in times else {},
        "speedups_vs_repaired_kvflow": {arm: times["kvflow-repaired"] / t for arm, t in times.items()} if "kvflow-repaired" in times else {},
        "parity_vs_gpu": {arm: verify_token_parity(reference, read_jsonl(suite_dir / arm / "requests.jsonl"))
                          for arm in results},
    }
    (suite_dir / "comparison.json").write_text(json.dumps(comparison, indent=2))


def retry_fig4_host_pools(out_root: Path, cand: Path, rev: str):
    manifest = {p["profile"]: p for p in json.loads((DATA_DIR / "manifest.json").read_text())}
    failed = [p.parent.parent.name for p in out_root.glob("fig4-*/kvflow/native-failure.json")]
    for name in sorted(failed, key=lambda n: (manifest[n]["new_tokens"], n)):
        # Keep device slots and inputs fixed. Up to 48 decimal GB leaves room for
        # concurrent pageable and pinned allocations on the 125 GiB A800 host.
        host_gb = 40 if manifest[name]["fixed_tokens"] == 4096 else 48
        print(f"[{name}] Documented native failure; checking a {host_gb} GB host pool", flush=True)
        run_fig4_profile(name, out_root, cand, rev, host_gb=host_gb, capacity_retry=True)


def run_fig5_profile(profile_name: str, host_gb: int, max_running: int, max_total_tokens: int, out_root: Path, cand: Path, rev: str):
    sys.path.insert(0, str(FIG5_DIR))
    sys.path.insert(0, str(cand / "python/sglang/srt"))
    spec = importlib.util.spec_from_file_location("fig5_run", FIG5_DIR / "run.py")
    fig = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fig)
    from hmm_shadow.agent_policy import AgentDistanceHMM

    manifest = json.loads((DATA_DIR / "manifest.json").read_text())
    desc = next(x for x in manifest if x["profile"] == profile_name)
    fpath = DATA_DIR / desc["file"]
    assert sha_bytes(fpath) == desc["sha256"]
    with gzip.open(fpath, "rt") as s:
        flows = [json.loads(l) for l in s if l.strip()]
    lanes = desc["workflows"]
    base_rev = subprocess.check_output(["git", "-C", str(ORIGINAL), "rev-parse", "HEAD"], text=True).strip()

    suite_dir = out_root / profile_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    model_path = suite_dir / "model.json"
    warmup_order_path = suite_dir / "warmup-order.json"
    results = {}

    def replay_concurrent(url: str, graph_active: bool, owner_arg: bool, ri: int, arm_dir: Path):
        prefix = "calibration" if ri == 0 else "heldout"
        gen_limit = 1 if ri == 0 else desc["new_tokens"]
        gate = threading.Event()
        cancelled = threading.Event()
        ready = threading.Barrier(lanes + 1, timeout=180)
        graph = fig.CurrentGraph(url, flows, active=graph_active)
        lock = threading.Lock()
        rows, clocks = [], []
        begin = 0.0
        with (arm_dir / f"{prefix}-{ri}-requests.jsonl").open("w", buffering=1) as log:
            def worker(i):
                owner = f"{profile_name}-{prefix}-w{i}-r{ri}"
                with fig.client() as http:
                    ready.wait()
                    gate.wait()
                    if cancelled.is_set():
                        return
                    flow = flows[i]
                    for j, step in enumerate(flow["runs"][ri]):
                        if j:
                            graph.update(http, i, j)
                        role = step["agent"]
                        tokens = flow["agents"][role] + step["suffix"]
                        row = fig.generate(http, url, tokens, role, gen_limit, f"{owner}-s{j}", owner if owner_arg else None)
                        with lock:
                            row.update(workflow=i, round_id=ri, stage=j, owner=owner)
                            rows.append(row)
                            log.write(json.dumps(row) + "\n")
                    with lock:
                        clocks.append(time.perf_counter() - begin)
                    graph.update(http, i, len(flow["stages"]))

            with ThreadPoolExecutor(lanes) as pool, fig.client() as http:
                futs = [pool.submit(worker, i) for i in range(lanes)]
                ready.wait()
                begin = time.perf_counter()
                try:
                    graph.update(http, 0, 0)
                except BaseException:
                    cancelled.set()
                    raise
                finally:
                    gate.set()
                for f in futs:
                    f.result()
        elapsed = time.perf_counter() - begin
        return dict(
            inclusive_group_s=elapsed,
            last_completion_s=max(clocks),
            mean_workflow_s=statistics.mean(clocks),
            cached_tokens=sum(r["cached_tokens"] for r in rows),
            generated_tokens=sum(len(r["output_ids"]) for r in rows),
        )

    # Preserve the original graph's partial replay separately from the repaired timing.
    planned = lanes * desc["stages"]
    failures = {}
    raw = suite_dir / "kvflow"
    if (raw / "summary.json").exists():
        results["kvflow"] = json.loads((raw / "summary.json").read_text())
    elif raw.is_dir():
        failure = raw_cache_failure(raw, planned, max_total_tokens, host_gb, base_rev, "heldout-1-requests.jsonl")
        if failure:
            failures["kvflow"] = failure
            print(f"[{profile_name}] Original KVFlow failure preserved ({failure['completed_requests']}/{planned})", flush=True)

    arm_specs = [
        ("gpu", ORIGINAL, base_rev, 0),
        ("kvflow-repaired", REPAIRED, REPAIRED_REV, 0),
        ("hmm-pure", cand, rev, 0),
        ("hmm-verified", cand, rev, 63),
    ]
    for arm, tree, arm_rev, width in arm_specs:
        arm_dir = suite_dir / arm
        if (arm_dir / "summary.json").exists():
            spec = json.loads((arm_dir / "launch-spec.json").read_text())
            cfg = json.loads((arm_dir / "server-config.json").read_text())
            assert spec["source_commit"] == arm_rev and spec["host_gb"] == (0 if arm == "gpu" else host_gb)
            assert cfg["max_total_tokens"] == max_total_tokens and cfg["max_running_requests"] == max_running
            assert len(read_jsonl(arm_dir / "heldout-1-requests.jsonl")) == planned
            results[arm] = json.loads((arm_dir / "summary.json").read_text())
            print(f"[{profile_name}] Reusing {arm}: {results[arm]['inclusive_group_s']:.3f}s", flush=True)
            continue
        graph_active = arm == "kvflow-repaired"
        print(f"[{profile_name}] Starting {arm} @ {arm_rev[:12]}", flush=True)
        with launch_qwen_tp1(
            arm, tree, arm_rev, arm_dir,
            context_len=desc["fixed_tokens"] + desc["dynamic_tokens"] + desc["new_tokens"] + 64,
            max_total_tokens=max_total_tokens,
            max_running_requests=max_running,
            host_gb=host_gb,
            cuda_graph_max_bs=max_running,
            model_path=model_path if arm.startswith("hmm") else None,
            verified_width=width,
        ) as (url, http):
            replay_concurrent(url, graph_active, arm.startswith("hmm"), 0, arm_dir)
            if not model_path.exists():
                obs = read_jsonl(arm_dir / "calibration-0-requests.jsonl")
                by = defaultdict(list)
                for r in obs:
                    by[r["owner"]].append(r)
                seqs = [[r["agent"] for r in sorted(by[o], key=lambda x: x["stage"])] for o in sorted(by)]
                AgentDistanceHMM.fit(seqs, clones=2, iterations=20).save(model_path)
                warmup_order_path.write_text(json.dumps([r["agent"] for r in obs]))
            order = json.loads(warmup_order_path.read_text())
            templates = {role: tok for fl in flows for role, tok in fl["agents"].items()}
            for role in order:
                for rep in range(2):
                    fig.generate(http, url, templates[role], role, 1, f"warm-{rep}-{role}")
            print(f"[{profile_name}] {arm} heldout replay ({planned} requests)", flush=True)
            summary = replay_concurrent(url, graph_active, arm.startswith("hmm"), 1, arm_dir)
        assert summary["generated_tokens"] == lanes * desc["stages"] * desc["new_tokens"]
        (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2))
        results[arm] = summary
        print(f"[{profile_name}] {arm}: {summary['inclusive_group_s']:.3f}s", flush=True)

    times = {k: v["inclusive_group_s"] for k, v in results.items()}
    comp = {
        "profile": profile_name,
        "commit": rev,
        "arms": results,
        "failures": failures,
        "speedups_vs_gpu": {k: times["gpu"] / t for k, t in times.items()},
        "speedups_vs_kvflow": {k: times["kvflow"] / t for k, t in times.items()} if "kvflow" in times else {},
        "speedups_vs_repaired_kvflow": {k: times["kvflow-repaired"] / t for k, t in times.items()},
    }
    (suite_dir / "comparison.json").write_text(json.dumps(comp, indent=2))
    print(f"[{profile_name}] vs repaired KVFlow", json.dumps(comp["speedups_vs_repaired_kvflow"], indent=2), flush=True)


def run_fig7_qwen16(out_root: Path, cand: Path, rev: str):
    """Run Figure 7 Qwen2.5-32B 16-lane PEER FinQA on single >=80GB GPU (TP=1 PP=1)."""
    sys.path.insert(0, str(FIG7_RECON))
    import bench as fig7_bench
    import workflows as fig7_wf

    # The external service uses the same graph protocol, with its own run label.
    fig7_bench.POLICIES["kvflow-repaired"] = "kvflow"
    base_rev = subprocess.check_output(["git", "-C", str(ORIGINAL), "rev-parse", "HEAD"], text=True).strip()
    out_dir = out_root / "fig7-qwen16"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig7_wf.read_templates()
    model_path = out_dir / "agent-hmm.json"
    cal_dir = out_dir / "servers/calibrate"
    if not model_path.exists():
        archive_partial(out_dir / "calibrate")
        with launch_qwen_tp1(
            "gpu", ORIGINAL, base_rev,
            cal_dir, context_len=1536, max_total_tokens=16384, max_running_requests=16,
            host_gb=8, cuda_graph_max_bs=16, model_path=None, verified_width=0,
        ) as (url, _):
            fig7_bench.run(argparse.Namespace(
                mode="calibrate", out=out_dir, device=0, lanes=16, model_dir=ROOT / "models/Qwen2.5-32B",
                url=url, server_log=cal_dir / "server.log", context=1536, output_cap=64, host_lookahead=False,
            ))

    specs = [
        ("capture", REPAIRED, REPAIRED_REV, 0),
        ("gpu", ORIGINAL, base_rev, 0),
        ("kvflow-repaired", REPAIRED, REPAIRED_REV, 0),
        ("hmm-role", cand, rev, 0),
    ]
    for mode, tree, arm_rev, width in specs:
        if (out_dir / mode / "summary.json").exists():
            continue
        archive_partial(out_dir / mode)
        srv_dir = out_dir / "servers" / mode
        policy_arm = "kvflow-repaired" if mode == "capture" else mode
        print(f"[fig7-qwen16] Starting {mode} @ {arm_rev[:12]}", flush=True)
        with launch_qwen_tp1(
            policy_arm, tree, arm_rev, srv_dir,
            context_len=1536, max_total_tokens=16384, max_running_requests=16,
            host_gb=12, cuda_graph_max_bs=16,
            model_path=model_path if policy_arm.startswith("hmm") else None,
            verified_width=width,
        ) as (url, _):
            fig7_bench.run(argparse.Namespace(
                mode=mode, out=out_dir, device=0, lanes=16, model_dir=ROOT / "models/Qwen2.5-32B",
                url=url, server_log=srv_dir / "server.log", context=1536, output_cap=64, host_lookahead=True,
            ))
            if mode == "capture":
                manifest = out_dir / "capture-manifest.json"
                info = json.loads(manifest.read_text())
                info.update(mode="natural repaired graph", source_commit=arm_rev)
                manifest.write_text(json.dumps(info, indent=2))
    fig7_bench.report(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "fig4", "fig4-host-retry", "fig5-c20", "fig5-c10", "fig7-qwen16"], default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--candidate-revision", required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.suite in ("all", "fig4"):
        for profile in json.loads((DATA_DIR / "manifest.json").read_text()):
            if profile["profile"].startswith("fig4-"):
                run_fig4_profile(profile["profile"], args.out, args.candidate_source, args.candidate_revision)
    if args.suite in ("all", "fig5-c20"):
        run_fig5_profile("fig5-qwen-512-c20", host_gb=36, max_running=20, max_total_tokens=28000, out_root=args.out, cand=args.candidate_source, rev=args.candidate_revision)
    if args.suite in ("all", "fig5-c10"):
        run_fig5_profile("fig5-qwen-1024-c10", host_gb=32, max_running=10, max_total_tokens=20000, out_root=args.out, cand=args.candidate_source, rev=args.candidate_revision)
    if args.suite in ("all", "fig7-qwen16"):
        run_fig7_qwen16(out_root=args.out, cand=args.candidate_source, rev=args.candidate_revision)
    if args.suite in ("all", "fig4", "fig4-host-retry"):
        retry_fig4_host_pools(args.out, args.candidate_source, args.candidate_revision)


if __name__ == "__main__":
    main()
