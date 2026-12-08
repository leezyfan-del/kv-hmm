"""Replay concurrent branching workflows through KVFlow /generate and record client metrics."""

import argparse
import hashlib
import json
import math
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


def role_prefixes():
    rng = random.Random(2025)
    return {role: [700 + role] + [rng.randrange(256, 32000) for _ in range(95)]
            for role in range(3)}


def steps(seed):
    # The executor (agent 1) is shared by planning and reflection. The backend
    # sees only ordinary requests. Phase and step labels are client-side evidence.
    rng = random.Random(seed)
    for phase, role in (("planning", 0), ("reflection", 2)):
        for _ in range(rng.randint(1, 4)):
            yield phase, role
            yield phase, 1
    yield "reflection", 2


def generate(session, url, payload):
    start = time.perf_counter()
    first_token = None
    output_ids = []
    meta = {}
    with session.post(url + "/generate", json=payload, stream=True, timeout=180) as reply:
        reply.raise_for_status()
        for line in reply.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            if line == b"data: [DONE]":
                break
            message = json.loads(line[6:])
            if "error" in message:
                raise RuntimeError(message["error"])
            if first_token is None and message["output_ids"]:
                first_token = time.perf_counter()
            output_ids.extend(message["output_ids"])
            meta = message["meta_info"]
    end = time.perf_counter()
    expected = payload["sampling_params"]["max_new_tokens"]
    if first_token is None or len(output_ids) != expected or meta["completion_tokens"] != expected:
        raise RuntimeError(f"Incomplete generation for {payload.get('rid')}: {meta}, {output_ids}")
    return dict(output_ids=output_ids, cached_tokens=meta["cached_tokens"],
                finish_reason=meta["finish_reason"], ttft_s=first_token - start, e2e_s=end - start)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:18081")
    parser.add_argument("--cohort", choices=["train", "test"], required=True)
    parser.add_argument("--instances", type=int, default=12)
    parser.add_argument("--instance-offset", type=int, default=0,
                        help="Start at this workflow index (changes both IDs and seeds)")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the client results")
    args = parser.parse_args()
    if not 1 <= args.instances <= 500 or not 1 <= args.concurrency <= args.instances:
        parser.error("Expected 1 <= concurrency <= instances <= 500")
    if args.instance_offset < 0 or args.instance_offset + args.instances > 500:
        parser.error("Workflow indices must be in [0, 500)")
    args.output.mkdir(parents=True, exist_ok=False)
    prefixes = role_prefixes()

    def run_instance(instance, warmup=False):
        base = (18000 if args.cohort == "test" else 0) + 20 * instance
        workflow = f"{args.cohort}-{instance}"
        schedule = [("warmup", role) for role in range(3)] if warmup else steps(base + 513)
        rows = []
        with requests.Session() as session:
            session.trust_env = False
            for step, (phase, role) in enumerate(schedule):
                # A distinct first suffix token preserves the exact warm role boundary.
                suffix = 60000 + base + step + (36000 if warmup else 0)
                payload = dict(input_ids=prefixes[role] + [suffix, 582],
                               agent_id=str(role), stream=True,
                               sampling_params=dict(temperature=0, max_new_tokens=4, ignore_eos=True))
                if not warmup:
                    payload.update(workflow_id=workflow, rid=f"{workflow}-{step}")
                result = generate(session, args.url, payload)
                rows.append(dict(workflow_id=workflow, step=step + 1, phase=phase,
                                 agent_id=str(role), rid=payload.get("rid"), **result))
        return rows

    with ThreadPoolExecutor(max_workers=args.concurrency) as pool:
        list(pool.map(lambda i: run_instance(i, warmup=True), range(args.concurrency)))
        start = time.perf_counter()
        indices = range(args.instance_offset, args.instance_offset + args.instances)
        rows = [row for run in pool.map(run_instance, indices) for row in run]
        wall = time.perf_counter() - start

    with (args.output / "requests.jsonl").open("w") as out:
        for row in rows:
            out.write(json.dumps(row) + "\n")
    summary = dict(cohort=args.cohort, instances=args.instances, instance_offset=args.instance_offset,
                   concurrency=args.concurrency,
                   requests=len(rows), requests_per_second=len(rows) / wall,
                   wall_seconds=wall, mean_cached_tokens=statistics.mean(r["cached_tokens"] for r in rows),
                   output_ids_sha256=hashlib.sha256(json.dumps([r["output_ids"] for r in rows]).encode()).hexdigest())
    for metric in ("ttft", "e2e"):
        values = sorted(row[metric + "_s"] * 1000 for row in rows)
        summary[metric + "_p50_ms"] = statistics.median(values)
        summary[metric + "_p95_ms"] = values[math.ceil(0.95 * len(values)) - 1]
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
