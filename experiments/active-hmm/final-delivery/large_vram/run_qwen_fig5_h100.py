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
BASE = ROOT / "runtime/kvflow-ab-baseline"
DATA_DIR = ROOT / "datasets/synthetic"
FIG4_DIR = ROOT / "experiments/active-hmm/paper-matched/fig4"
FIG5_DIR = ROOT / "experiments/active-hmm/paper-matched/fig5"
FIG7_RECON = ROOT / "experiments/active-hmm/paper-matched/fig7-reconstructed"


def sha_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()]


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
):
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
    if verified_width > 0:
        cmd += [
            "--disable-overlap-schedule",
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
    with (out_dir / "server.log").open("w") as log:
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            start = time.monotonic()
            while time.monotonic() - start < 360:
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


def run_fig5_profile(profile_name: str, host_gb: int, max_running: int, max_total_tokens: int, out_root: Path, cand: Path, rev: str):
    sys.path.insert(0, str(FIG5_DIR))
    sys.path.insert(0, str(cand / "python/sglang/srt"))
    import importlib.util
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
    base_rev = subprocess.check_output(["git", "-C", str(BASE), "rev-parse", "HEAD"], text=True).strip()

    suite_dir = out_root / profile_name
    suite_dir.mkdir(parents=True, exist_ok=True)
    model_path = suite_dir / "model.json"
    warmup_order_path = suite_dir / "warmup-order.json"
    results = {}

    def replay_concurrent(url: str, graph_active: bool, owner_arg: bool, ri: int, arm_dir: Path):
        prefix = "calibration" if ri == 0 else "heldout"
        gen_limit = 1 if ri == 0 else desc["new_tokens"]
        gate = threading.Event()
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
                graph.update(http, 0, 0)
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

    arm_specs = [
        ("gpu", BASE, base_rev, 0),
        ("kvflow", BASE, base_rev, 0),
        ("hmm-pure", cand, rev, 0),
        ("hmm-verified", cand, rev, 63),
    ]
    for arm, tree, arm_rev, width in arm_specs:
        arm_dir = suite_dir / arm
        if (arm_dir / "summary.json").exists():
            results[arm] = json.loads((arm_dir / "summary.json").read_text())
            continue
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
            replay_concurrent(url, arm == "kvflow", arm.startswith("hmm"), 0, arm_dir)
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
            summary = replay_concurrent(url, arm == "kvflow", arm.startswith("hmm"), 1, arm_dir)
            (arm_dir / "summary.json").write_text(json.dumps(summary, indent=2))
            results[arm] = summary

    gpu_s = results["gpu"]["inclusive_group_s"]
    kv_s = results["kvflow"]["inclusive_group_s"]
    comp = {
        "profile": profile_name,
        "commit": rev,
        "arms": results,
        "speedups_vs_gpu": {k: gpu_s / v["inclusive_group_s"] for k, v in results.items()},
        "speedups_vs_kvflow": {k: kv_s / v["inclusive_group_s"] for k, v in results.items()},
    }
    (suite_dir / "comparison.json").write_text(json.dumps(comp, indent=2))
    print(f"[{profile_name}]", json.dumps(comp["speedups_vs_kvflow"], indent=2), flush=True)


def run_fig7_qwen16(out_root: Path, cand: Path, rev: str):
    """Run Figure 7 Qwen2.5-32B 16-lane PEER FinQA on single >=80GB GPU (TP=1 PP=1)."""
    sys.path.insert(0, str(FIG7_RECON))
    import bench as fig7_bench
    import workflows as fig7_wf

    out_dir = out_root / "fig7-qwen16"
    out_dir.mkdir(parents=True, exist_ok=True)
    fig7_wf.read_templates()
    model_path = out_dir / "agent-hmm.json"
    cal_dir = out_dir / "calibrate"
    if not model_path.exists():
        with launch_qwen_tp1(
            "gpu", BASE, subprocess.check_output(["git", "-C", str(BASE), "rev-parse", "HEAD"], text=True).strip(),
            cal_dir, context_len=1536, max_total_tokens=16384, max_running_requests=16,
            host_gb=8, cuda_graph_max_bs=16, model_path=None, verified_width=0,
        ) as (url, _):
            fig7_bench.run(argparse.Namespace(
                mode="calibrate", out=out_dir, device=0, lanes=16, model_dir=ROOT / "models/Qwen2.5-32B",
                url=url, server_log=cal_dir / "server.log", context=1536, output_cap=64, host_lookahead=False,
            ))

    base_rev = subprocess.check_output(["git", "-C", str(BASE), "rev-parse", "HEAD"], text=True).strip()
    specs = [
        ("capture", BASE, base_rev, 0),
        ("gpu", BASE, base_rev, 0),
        ("kvflow", BASE, base_rev, 0),
        ("hmm-role", cand, rev, 0),
    ]
    for mode, tree, arm_rev, width in specs:
        if (out_dir / mode / "summary.json").exists():
            continue
        srv_dir = out_dir / "servers" / mode
        policy_arm = "gpu" if mode == "gpu" else ("hmm" if mode == "hmm-role" else "kvflow")
        with launch_qwen_tp1(
            policy_arm, tree, arm_rev, srv_dir,
            context_len=1536, max_total_tokens=16384, max_running_requests=16,
            host_gb=12, cuda_graph_max_bs=16,
            model_path=model_path if policy_arm == "hmm" else None,
            verified_width=width,
        ) as (url, _):
            fig7_bench.run(argparse.Namespace(
                mode=mode, out=out_dir, device=0, lanes=16, model_dir=ROOT / "models/Qwen2.5-32B",
                url=url, server_log=srv_dir / "server.log", context=1536, output_cap=64, host_lookahead=True,
            ))
        fig7_bench.report(out_dir)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["all", "fig5-c20", "fig5-c10", "fig7-qwen16"], default="all")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--candidate-source", type=Path, required=True)
    parser.add_argument("--candidate-revision", required=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    if args.suite in ("all", "fig5-c20"):
        run_fig5_profile("fig5-qwen-512-c20", host_gb=36, max_running=20, max_total_tokens=28000, out_root=args.out, cand=args.candidate_source, rev=args.candidate_revision)
    if args.suite in ("all", "fig5-c10"):
        run_fig5_profile("fig5-qwen-1024-c10", host_gb=32, max_running=10, max_total_tokens=20000, out_root=args.out, cand=args.candidate_source, rev=args.candidate_revision)
    if args.suite in ("all", "fig7-qwen16"):
        run_fig7_qwen16(out_root=args.out, cand=args.candidate_source, rev=args.candidate_revision)


if __name__ == "__main__":
    main()
