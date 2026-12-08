"""Two live workflow lanes with a staggered stage and one synchronized graph per wave."""
import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from types import SimpleNamespace
from unittest.mock import patch

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_active_hmm as runner
from bench_active_hmm import generate, make_workload, write_json


def session():
    client = requests.Session()
    client.trust_env = False
    return client


def graph_for_wave(stages, wave, terminal=False):
    # Only the current role and possible locations of future roles are visible.
    # No future stochastic branch selections are supplied.
    distances = {}
    for _, (stage, current, _) in wave:
        for t, candidates in enumerate(stages):
            for role in candidates:
                distance = (t - stage) % len(stages)
                if terminal and t < stage:
                    distance = len(stages)
                if t == stage and role != current:
                    distance = len(stages)
                distances[role] = min(distances.get(role, distance), distance)
    return distances


def replay(args):
    args.out.mkdir()
    agents, stages, workflows = make_workload(args.profile, args.cohort, args.instances)
    new_tokens, concurrency = 8, 2
    rows = []
    waves = []
    with session() as ctl, session() as lane0, session() as lane1, ThreadPoolExecutor(2) as pool:
        cfg = ctl.get(args.url + "/get_server_info", timeout=90)
        cfg.raise_for_status()
        write_json(args.out / "server-config.json", cfg.json())
        for role, prefix in agents.items():
            for repeat in range(2):
                response = ctl.post(args.url + "/generate", json=dict(
                    input_ids=prefix, agent_id=role, sampling_params=dict(
                        max_new_tokens=1, temperature=0, ignore_eos=True)), timeout=180)
                response.raise_for_status()
                assert len(response.json()["output_ids"]) == 1

        def request(wid, step, lane, barrier, wave_start, sequence):
            stage, role, ids = step
            timing = time.perf_counter
            payload = dict(rid=f"{wid}-{stage}", workflow_id=wid, agent_id=role,
                           input_ids=ids, stream=True, sampling_params=dict(
                               temperature=0, max_new_tokens=new_tokens, ignore_eos=True))
            barrier.wait(timeout=30)
            start = timing()
            result = generate(lane, args.url, payload)
            end = timing()
            return dict(rid=payload["rid"], workflow_id=wid, stage=stage, agent=role,
                        wave=sequence, start_s=start-begin, end_s=end-begin,
                        step_ttft_s=start-wave_start+result["ttft_s"], step_s=end-wave_start,
                        prompt_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(), **result)

        begin = time.perf_counter()
        for group in range(0, len(workflows), concurrency):
            pair = workflows[group:group+concurrency]
            for tick in range(len(stages) + 1):
                wave = [(wid, seq[tick-i]) for i, (wid, seq) in enumerate(pair)
                        if 0 <= tick-i < len(seq)]
                if not wave:
                    continue
                global_step = len(waves)
                distances = graph_for_wave(stages, wave, terminal=TERMINAL_GRAPH)
                groups = {}
                for role, distance in distances.items():
                    groups.setdefault(distance, []).append(role)
                wave_start = time.perf_counter()
                if args.graph:
                    upd = ctl.post(args.url + "/v1/update", json=dict(agent_data=distances,
                                   timestep_data=groups, timestep_cnt=global_step), timeout=60)
                    upd.raise_for_status()
                    assert upd.json()["status"] == "success"
                graph_elapsed = time.perf_counter()-wave_start if args.graph else 0.
                barrier = Barrier(len(wave))
                pending = [pool.submit(request, wid, step, [lane0,lane1][i], barrier, wave_start,
                                       global_step) for i,(wid,step) in enumerate(wave)]
                complete = [f.result() for f in pending]
                overlapped = len(complete)==2 and max(r["start_s"] for r in complete) < min(r["end_s"] for r in complete)
                rows.extend(complete)
                waves.append(dict(wave=global_step, batch_size=len(wave), overlap=overlapped,
                                  graph_s=graph_elapsed, distances_sent=distances if args.graph else None,
                                  requests=[r["rid"] for r in complete]))
        elapsed = time.perf_counter()-begin
    for name, items in (("requests",rows),("waves",waves)):
        with (args.out/f"{name}.jsonl").open("w") as file:
            for item in items:
                file.write(json.dumps(item)+"\n")
    fixed = len(next(iter(agents.values())))
    summary = dict(cohort=args.cohort, profile=args.profile, terminal_graph=TERMINAL_GRAPH, concurrency=2, instances=len(workflows),
                   requests=len(rows), req_s=len(rows)/elapsed, elapsed_s=elapsed,
                   output_tokens_s=new_tokens*len(rows)/elapsed,
                   cached_tokens=sum(r["cached_tokens"] for r in rows),
                   steps_with_full_prefix_cached=sum(r["cached_tokens"]>=fixed for r in rows),
                   prompt_tokens=(fixed+32)*len(rows),
                   graph_updates=len(waves) if args.graph else 0, two_request_waves=sum(w["batch_size"]==2 for w in waves),
                   overlapping_waves=sum(w["overlap"] for w in waves))
    for key in ("ttft_s","e2e_s","step_ttft_s","step_s"):
        values=sorted(r[key]*1000 for r in rows)
        summary[key[:-2]+"_p50_ms"]=statistics.median(values)
        summary[key[:-2]+"_p95_ms"]=values[math.ceil(len(values)*.95)-1]
    assert summary["overlapping_waves"] == summary["two_request_waves"] > 0
    write_json(args.out/"summary.json",summary)
    print(json.dumps(summary),flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--terminal-graph", action="store_true")
    options = parser.parse_args()
    TERMINAL_GRAPH = options.terminal_graph
    results_dir = HERE / "dag" if TERMINAL_GRAPH else HERE
    results_dir.mkdir(exist_ok=True)
    args = SimpleNamespace(profile="branch", cohort="heldout-concurrent-v1", instances=4,
                           candidate_source=ROOT/"runtime/kvflow-hmm-v1-full", candidate_flag=[],
                           baseline_source=ROOT/"runtime/kvflow-ab-baseline",device="1",
                           tokens=3072, log_level="info", audit=False,audit_waits=False,instance_offset=0,markov_model=None,
                           model=HERE.parent/"active-agent.json")
    # Reuse the serial benchmark's isolated server startup/provenance/cleanup.
    with patch.object(runner,"replay",replay):
        for i,arm in enumerate(("kvflow","hmm","hmm","kvflow"),1):
            directory=results_dir/f"{i:02}-{arm}"
            if not directory.exists():
                runner.serve_one(args,arm,directory)
    dirs=sorted(results_dir.glob("[0-9][0-9]-*"))
    for directory in dirs:
        score_file = directory/"client"/"summary.json"
        result = json.loads(score_file.read_text())
        waves = [json.loads(line) for line in (directory/"client"/"waves.jsonl").read_text().splitlines()]
        result["graph_mean_ms"] = statistics.mean(w["graph_s"] * 1000 for w in waves)
        log_text = (directory/"server.log").read_text(errors="replace")
        # Warmup uses one outstanding HTTP request. These multi-request batches
        # and alongside-running prefills therefore belong to the measured workload.
        prefills = re.findall(r"Prefill batch. #new-seq: (\d+).*?#running-req: (\d+)", log_text)
        result["batched_prefills"] = sum(int(added) >= 2 for added, running in prefills)
        result["prefills_alongside_running"] = sum(int(running) > 0 for added, running in prefills)
        write_json(score_file, result)
    try:
        report=runner.compare(dirs)
    except ValueError as exc:
        # Dynamic packing can change greedy token choices. Preserve evidence for
        # every arm and call these timings descriptive when equality fails.
        invariant_keys = ("model_path", "dtype", "chunked_prefill_size", "context_length",
                          "max_total_tokens", "hicache_size", "enable_holding", "load_ahead_step",
                          "evict_pri_level", "random_seed", "decode_attention_backend",
                          "prefill_attention_backend", "tp_size", "pp_size")
        by_run = {}
        configs = {}
        metrics = {}
        for path in dirs:
            lines=(path/"client/requests.jsonl").read_text().splitlines()
            by_run[path.name]=[json.loads(line) for line in lines]
            cfg=json.loads((path/"client/server-config.json").read_text())
            configs[path.name]={key:cfg[key] for key in invariant_keys}
            metrics[path.name]=json.loads((path/"client/summary.json").read_text())
        differences = []
        names=list(by_run)
        for i, left in enumerate(names):
            for right in names[i+1:]:
                pairs=list(zip(by_run[left],by_run[right],strict=True))
                changed=[]
                for a,b in pairs:
                    for field in ("rid","agent","stage","prompt_sha256","finish_reason"):
                        if a[field] != b[field]:
                            raise ValueError(f"request mismatch: {left}, {right}, {field}")
                    if a["output_ids"] != b["output_ids"]:
                        changed.append(dict(rid=a["rid"],left=a["output_ids"],right=b["output_ids"]))
                differences.append(dict(left=left,right=right,output_mismatch_count=len(changed),examples=changed))
        report=dict(equal_requests_finish_reasons_and_budgets=all(c==configs[names[0]] for c in configs.values()),
                    equal_output_ids=False, strict_comparison_error=str(exc), measured_metrics_per_run=metrics,
                    pairwise_token_comparisons=differences)
    write_json(results_dir/"comparison.json",report)
    print(json.dumps(report,indent=2))
