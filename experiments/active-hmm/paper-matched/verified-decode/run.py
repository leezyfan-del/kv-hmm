"""Replay the unchanged Fig. 4 request stream with a common execution configuration."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent / "fig4"))
from run import load_profile, record_policy_launch, replay, root, write_json


def measure(args, arm):
    profile, agents, stages, requests_, digest = load_profile(args.profile)
    base = root / "runtime/kvflow-ab-baseline"
    candidate = root / "runtime/kvflow-hmm-verify-decode"
    if arm.endswith("-reference"):
        candidate = root / "runtime/kvflow-hmm-verify-reference"
    if arm.endswith("-refresh"):
        candidate = root / "runtime/kvflow-hmm-verify-repair"
    if getattr(args, "candidate_source", None) is not None:
        candidate = args.candidate_source.resolve()
        actual = subprocess.check_output(["git", "-C", str(candidate), "rev-parse", "HEAD"],
                                         text=True).strip()
        if actual != args.candidate_revision:
            raise ValueError(f"Expected candidate {args.candidate_revision}, found {actual}")
    tree = base if arm in ("gpu", "kvflow") else candidate
    if subprocess.check_output(["git", "-C", str(tree), "status", "--porcelain"]):
        raise ValueError("Freeze candidate and baseline source before replay")
    cache = "hmm" if arm.startswith("hmm") else "gpu" if arm == "gpu" else "kvflow"
    out = here / args.cohort / arm
    out.mkdir(exist_ok=False, parents=True)
    ctx = profile["fixed_tokens"] + profile["dynamic_tokens"] + profile["new_tokens"] + 32
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    host_gb = getattr(args, "host_gb", 12)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(args.device), KVFLOW_PORT=str(port),
               KVFLOW_CONTEXT=str(ctx), KVFLOW_TOKENS=str(3*ctx), KVFLOW_HOST_GIB=str(host_gb),
               PYTHONPATH=f"{tree}/python:{tree}")
    admission = getattr(args, "admission", 32)
    cmd = [root/"scripts/serve.sh","Meta-Llama-3.1-8B", "gpu" if cache=="gpu" else "kvflow",
           "--max-running-requests",str(admission),"--disable-overlap-schedule"]
    if cache == "hmm":
        cmd += ["--hmm-cache-model",here.parent/"fig4/training"/f"b{profile['branches']}.model.json",
                "--hmm-cache-prefix-lookahead","--hmm-cache-host-lookahead"]
    if "-" in arm:
        suffix = arm.removesuffix("-refresh").rsplit("-", 1)[1]
        if arm.endswith("-refresh"):
            cmd.append("--verified-repeat-refresh")
        cmd += ["--verified-repeat-tokens",str(args.width),"--verified-repeat-gate",
                "hmm" if suffix == "verify" else suffix]
    url = f"http://127.0.0.1:{port}"
    write_json(out/"spec.json",dict(profile=profile,source_jsonl_sha256=digest,device=args.device,
               gpu_slots=3*ctx,host_gb=(0 if cache=="gpu" else host_gb),rounds=args.rounds,
               command=list(map(str,cmd)), policy=cache, width=args.width, admission=admission, warmup_per_role=2))
    with (out/"server.log").open("x") as log:
        proc = subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            ready = requests.Session()
            ready.trust_env = False
            for _ in range(180):
                if proc.poll() is not None:
                    raise RuntimeError(f"{arm} server exited with {proc.returncode}")
                try:
                    if ready.get(url+"/get_model_info",timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(arm)
            record_policy_launch(out, proc.pid, tree)
            summary = replay(args,profile,agents,stages,requests_,url,out,cache)
            cfg = json.loads((out/"server-config.json").read_text())
            assert cfg["disable_overlap_schedule"] and cfg["max_running_requests"] == admission
            assert cfg["max_total_tokens"] == 3*ctx and cfg["disable_cuda_graph"]
            summary["served_as"] = arm
            write_json(out/"summary.json",summary)
            print(arm,summary["ten_round_series_s"],flush=True)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device",type=int,required=True)
    p.add_argument("--profile",required=True)
    p.add_argument("--cohort",required=True)
    p.add_argument("--rounds",type=int,choices=range(1,11),default=10)
    p.add_argument("--width",type=int,choices=range(1,65),default=31)
    p.add_argument("--host-gb", type=int, default=12, help="Common decimal GB of host KV per cache policy")
    p.add_argument("--admission", type=int, default=32, help="Server limit on real concurrent requests")
    p.add_argument("--candidate-source", type=Path)
    p.add_argument("--candidate-revision", help="Full Git commit of the alternate frozen candidate")
    p.add_argument("--arm",nargs="+",required=True,choices=["gpu","kvflow","hmm","hmm-verify","kvflow-verify","kvflow-period","hmm-period","hmm-reference","kvflow-reference","hmm-period-refresh","kvflow-period-refresh","hmm-reference-refresh","kvflow-reference-refresh","hmm-adaptive-refresh","kvflow-adaptive-refresh"])
    options = p.parse_args()
    if min(options.host_gb, options.admission) < 1:
        p.error("--host-gb and --admission must be positive")
    if bool(options.candidate_source) != bool(options.candidate_revision):
        p.error("--candidate-source and --candidate-revision must be supplied together")
    if any("adaptive" in a for a in options.arm) and not options.candidate_source:
        p.error("select the frozen adaptive decoder with --candidate-source and --candidate-revision")
    for arm_ in options.arm:
        measure(options,arm_)
