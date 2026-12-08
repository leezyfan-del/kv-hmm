"""Start a local KVFlow server, exercise the checkpoint and a cache-constrained workflow, then stop it."""
import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import time

import requests

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/synthetic"


def record_launch(output, pid):
    proc = Path("/proc") / str(pid)
    keys = {b"CUDA_VISIBLE_DEVICES", b"SGLANG_PP_LAYER_PARTITION", b"HF_HUB_OFFLINE", b"TRANSFORMERS_OFFLINE"}
    env = {}
    for entry in (proc / "environ").read_bytes().split(b"\0"):
        key, _, value = entry.partition(b"=")
        if key in keys:
            env[key.decode()] = value.decode()
    git = ["git", "-C", str(ROOT / "source/KVFlow")]
    commit = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
    diff = subprocess.check_output([*git, "diff", "--binary", "HEAD"])
    if diff:
        (output / "source-changes.patch").write_bytes(diff)
    argv = (proc / "cmdline").read_bytes().rstrip(b"\0").decode().split("\0")
    files = ["scripts/accept.py", "scripts/serve.sh", "environment/runtime.sh", "configs/rtx4090.env",
             "configs/models.lock.json", "datasets/synthetic/manifest.json", "datasets/peer/manifest.json"]
    if "--hmm-shadow-log" in argv:
        backend = ROOT / "source/KVFlow"
        files.extend(str(path.relative_to(ROOT)) for path in sorted(
            (backend / "python/sglang/srt/hmm_shadow").glob("*.py")
        ))
        files.append("source/KVFlow/scripts/hmm_shadow.py")
    if "--hicache-bulk-load" in argv:
        files.append("source/KVFlow/python/sglang/srt/mem_cache/kv_load.py")
    hashes = {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in files}
    record = dict(source_commit=commit, source_diff_sha256=hashlib.sha256(diff).hexdigest(),
                  command=argv, environment=env, file_sha256=hashes)
    if "--hmm-shadow-model" in argv:
        model_file = Path(argv[argv.index("--hmm-shadow-model") + 1])
        record["hmm_model_sha256"] = hashlib.sha256(model_file.read_bytes()).hexdigest()
    (output / "launch.json").write_text(json.dumps(record, indent=2) + "\n")


def post(client, url, path, payload, timeout=120):
    response = client.post(url + path, json=payload, timeout=timeout)
    response.raise_for_status()
    data = response.json()
    if "error" in data or data.get("status") == "error":
        raise RuntimeError(data)
    return data


def generate(client, url, query, count, agent):
    data = post(client, url, "/generate", {**query, "agent_id": agent,
                "sampling_params": {"temperature": 0, "max_new_tokens": count, "ignore_eos": True}})
    if data["meta_info"]["completion_tokens"] != count or len(data["output_ids"]) != count:
        raise RuntimeError(f"Incomplete generation for agent {agent}: {data}")
    return data


def run_workflow(client, url, mode, output, profile, rounds, workflow_id=None):
    with gzip.open(DATA / profile["file"], "rt") as stream:
        workflow = json.loads(next(stream))
    info_response = client.get(url + "/get_server_info", timeout=60)
    info_response.raise_for_status()
    info = info_response.json()
    (output / "server-config.json").write_text(json.dumps(info, indent=2) + "\n")
    if bool(info["enable_hierarchical_cache"]) != (mode != "gpu"):
        raise RuntimeError("Unexpected hierarchical-cache setting")
    if mode == "kvflow" and (not info["enable_holding"] or info["disable_prefetch"] or info["disable_kv_pf"]):
        raise RuntimeError("Workflow-aware eviction or KV prefetch disabled")
    question_path = ROOT / "datasets/peer/v20240704/FinQA.jsonl"
    with question_path.open() as stream:
        question = json.loads(next(stream))["text"]
    prompt = {"text": question}
    first = generate(client, url, prompt, 12, "999")
    replay = generate(client, url, prompt, 12, "999")
    if replay["output_ids"] != first["output_ids"] or replay["meta_info"]["cached_tokens"] <= 0:
        raise RuntimeError("Deterministic replay or prefix reuse check failed")
    (output / "finqa-example.json").write_text(json.dumps({"input": question, "first": first, "replay": replay},
                                                          ensure_ascii=False, indent=2) + "\n")
    agents = workflow["agents"]
    for agent, fixed in agents.items():
        for _ in range(2):
            generate(client, url, {"input_ids": fixed}, 1, agent)
    stage_of = {agent: stage for stage, choices in enumerate(workflow["stages"]) for agent in choices}
    ticks = 0
    round_seconds = []
    cached = []
    ids = []
    with (output / "requests.jsonl").open("w") as log:
        for i, steps in enumerate(workflow["runs"][:rounds]):
            begin = time.perf_counter()
            for stage, step in enumerate(steps):
                agent = step["agent"]
                # The next activation in a ten-stage cyclic, deterministic graph.
                if mode == "kvflow":
                    n_stages = len(workflow["stages"])
                    distances = {key: (pos - stage) % n_stages for key, pos in stage_of.items()}
                    # A sibling at the current stage can next run on the next cycle.
                    for sibling in workflow["stages"][stage]:
                        if sibling != agent:
                            distances[sibling] = n_stages
                    groups = {}
                    for key, distance in distances.items():
                        groups.setdefault(distance, []).append(key)
                    reply = post(client, url, "/v1/update", {"agent_data": distances,
                                      "timestep_data": groups, "timestep_cnt": ticks})
                    if reply.get("status") != "success":
                        raise RuntimeError(reply)
                before_request = time.perf_counter()
                query = {"input_ids": agents[agent] + step["suffix"]}
                if workflow_id is not None:
                    query["workflow_id"] = workflow_id
                result = generate(client, url, query, profile["new_tokens"], agent)
                elapsed = time.perf_counter() - before_request
                meta = result["meta_info"]
                if meta["prompt_tokens"] != profile["fixed_tokens"] + profile["dynamic_tokens"]:
                    raise RuntimeError(f"Unexpected token count: {meta}")
                log.write(json.dumps({"round": i, "stage": stage, "agent": agent, "elapsed_s": elapsed,
                                      "output_ids": result["output_ids"], "meta_info": meta}) + "\n")
                log.flush()
                cached.append(meta["cached_tokens"])
                ids.append(result["output_ids"])
                ticks += 1
            round_seconds.append(time.perf_counter() - begin)
    return {"measured_requests": ticks, "generated_tokens": sum(map(len, ids)),
            "replay_cached_tokens": replay["meta_info"]["cached_tokens"],
            "workflow_cached_tokens": sum(cached), "round_latency_s": round_seconds,
            "mean_round_latency_s": statistics.mean(round_seconds)}


def validate_shadow(output, expected_rows):
    path = output / "shadow.jsonl"
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if path.exists():
            lines = path.read_bytes().splitlines(keepends=True)
            if len(lines) >= expected_rows and lines[-1].endswith(b"\n"):
                break
        time.sleep(0.05)
    else:
        raise RuntimeError(f"Incomplete shadow trace in {path}")
    rows = [json.loads(line) for line in lines]
    replies = [json.loads(line) for line in (output / "requests.jsonl").read_text().splitlines()]
    if [r["rid"] for r in rows] != [r["meta_info"]["id"] for r in replies]:
        raise RuntimeError("Shadow observations differ from completed HTTP request IDs")
    for step, (row, reply) in enumerate(zip(rows, replies, strict=True), 1):
        if (row["step"] != step or row["agent_id"] != reply["agent"] or
                row["output_tokens"] != len(reply["output_ids"]) or
                row["stop_reason"] != reply["meta_info"]["finish_reason"]["type"]):
            raise RuntimeError(f"Invalid shadow observation at step {step}")
    return {
        "observations": len(rows),
        "with_host_hits": sum(r["host_matched_tokens"] > 0 for r in rows),
        "entirely_host_hits": sum(r["device_matched_tokens"] == 0 and r["host_matched_tokens"] > 0 for r in rows),
        "host_matched_tokens": sum(r["host_matched_tokens"] for r in rows),
        "distinct_matched_prefixes": len({r["prefix"] for r in rows if r["matched_tokens"]}),
        "predictions": sum("posterior" in r for r in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["Meta-Llama-3.1-8B", "Qwen2.5-32B", "Qwen3-8B"], nargs="?",
                        default="Meta-Llama-3.1-8B")
    parser.add_argument("--mode", choices=["gpu", "hicache", "kvflow"], default="kvflow")
    singles = {row["profile"]: row for row in json.loads((DATA / "manifest.json").read_text())
               if row["workflows"] == 1}
    parser.add_argument("--profile", choices=singles, default="smoke-4090")
    parser.add_argument("--rounds", type=int, help="run a prefix of the selected trace")
    parser.add_argument("--output-root", type=Path, default=ROOT / "experiments",
                        help="Store timestamped verification runs under this directory")
    parser.add_argument("--hicache-bulk-load", action="store_true",
                        help="Exercise the single-kernel H2D path on supported hierarchical caches")
    parser.add_argument("--hmm-shadow", action="store_true",
                        help="Record and validate workflow observations in shadow.jsonl")
    parser.add_argument("--hmm-shadow-model", type=Path, help="Also predict with this fitted HMM")
    args = parser.parse_args()
    profile = singles[args.profile]
    rounds = args.rounds if args.rounds is not None else profile["rounds"]
    if not 1 <= rounds <= profile["rounds"]:
        parser.error("--rounds exceeds the selected trace")
    spec = next(m for m in json.loads((ROOT / "configs/models.lock.json").read_text())
                if m["repo"].split("/")[-1] == args.model)
    for f in spec["files"]:
        p = ROOT / "models" / args.model / f["path"]
        if not p.is_file() or p.stat().st_size != f["bytes"]:
            parser.exit(2, f"Model file incomplete: {p}\n")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    output = args.output_root.resolve() / f"{stamp}_{args.model}_{args.mode}_{args.profile}"
    output.mkdir(parents=True)
    print(output, flush=True)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(os.environ, KVFLOW_PORT=str(port), KVFLOW_LOG_LEVEL="debug")
    if args.profile != "smoke-4090":
        context = profile["fixed_tokens"] + profile["dynamic_tokens"] + profile["new_tokens"] + 32
        env.setdefault("KVFLOW_CONTEXT", str(context))
        # Leave space for the active prefix, the lookahead prefix and outstanding
        # copies while a pipeline stage is reclaiming old cache entries.
        env.setdefault("KVFLOW_TOKENS", str(3 * context))
        cfg = json.loads((ROOT / "models" / args.model / "config.json").read_text())
        layers = 22 if args.model == "Qwen2.5-32B" else cfg["num_hidden_layers"]
        head_dim = cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
        kv_bytes = 4 * head_dim * cfg["num_key_value_heads"] * layers
        host = kv_bytes * profile["fixed_tokens"] * profile["branches"] * profile["stages"]
        env.setdefault("KVFLOW_HOST_GIB", str(max(2, math.ceil(1.5 * host / 2**30))))
    client = requests.Session()
    client.trust_env = False
    log_path = output / "server.log"
    with log_path.open("w") as log:
        command = [ROOT / "scripts/serve.sh", args.model, args.mode]
        if args.hicache_bulk_load:
            command.append("--hicache-bulk-load")
        track = args.hmm_shadow or args.hmm_shadow_model is not None
        if track:
            command.extend(["--hmm-shadow-log", output / "shadow.jsonl"])
        if args.hmm_shadow_model is not None:
            command.extend(["--hmm-shadow-model", args.hmm_shadow_model.resolve()])
        process = subprocess.Popen(command, env=env, cwd=ROOT,
                                   stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 720
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited with {process.returncode}; see {log_path}")
                try:
                    if client.get(url + "/get_model_info", timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(1)
            else:
                raise RuntimeError(f"Readiness timeout; see {log_path}")
            record_launch(output, process.pid)
            summary = run_workflow(client, url, args.mode, output, profile, rounds, stamp if track else None)
            if track:
                summary["shadow"] = validate_shadow(output, summary["measured_requests"])
                if args.hmm_shadow_model and summary["shadow"]["predictions"] != summary["measured_requests"]:
                    raise RuntimeError("Missing HMM prediction for a completed request")
            log_end = log_path.stat().st_size
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            except ProcessLookupError:
                pass
            client.close()
    with log_path.open("rb") as stream:
        server_log = stream.read(log_end).decode(errors="replace")
    failures = [line for line in server_log.splitlines() if
                any(s in line for s in ("Failed to update agent timesteps", "[Prefetch] Exception",
                                        "Error during load operation", "Traceback (most recent call last)",
                                        "failed unexpectedly"))]
    config = json.loads((output / "server-config.json").read_text())
    ranks = {str(i): {"steps": [], "submitted": 0, "completed": 0}
             for i in range(config["pp_size"])}
    pending = {}
    future_submits = future_done = completed = 0
    for line in server_log.splitlines():
        rank_match = re.search(r"\bPP(\d+)\b", line)
        rank = rank_match.group(1) if rank_match else "0"
        update = re.search(r"Received agent timestep update request:.*?, (\d+)\s*$", line)
        if update:
            ranks[rank]["steps"].append(int(update[1]))
        submit = re.search(r"\[Load\]\[submit\] back priority=(\d+) total_len=\d+ node=(\d+)", line)
        done = re.search(r"\[Load\]\[Result\] Node (\d+) loading successfully", line)
        if submit:
            ahead = int(submit[1]) >= 2
            pending[(rank, submit[2])] = ahead
            future_submits += int(ahead)
            ranks[rank]["submitted"] += int(ahead)
        if done:
            completed += 1
            ahead = int(pending.pop((rank, done[1]), False))
            future_done += ahead
            ranks[rank]["completed"] += ahead
    updates = sum(len(values["steps"]) for values in ranks.values())
    expected_steps = list(range(summary["measured_requests"]))
    valid = all(v["steps"] == expected_steps and v["completed"] > 0 for v in ranks.values())
    if failures or (args.mode == "kvflow" and not valid):
        raise RuntimeError(f"Cache path validation failed: updates={updates}, future_loads={future_done}, "
                           f"completed_loads={completed}, errors={failures[:2]}; see {log_path}")
    summary.update(model=args.model, revision=spec["revision"], mode=args.mode, trace=profile["file"], rounds=rounds,
                   status="passed", trace_sha256=profile["sha256"], pp_size=config["pp_size"],
                   rank_events=ranks, timestep_updates=updates, future_prefetch_submissions=future_submits,
                   future_prefetch_completions=future_done,
                   completed_host_loads=completed)
    (output / "result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
