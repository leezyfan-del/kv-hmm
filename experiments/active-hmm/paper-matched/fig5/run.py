"""Direct Fig. 5 reconstruction replay. 4 complete DAGs and 64-client admission probe."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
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
import sys
import threading
import time

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT / "scripts"))
from run_active_hmm import record_policy_launch
from bench_active_hmm import write_json
BASE = ROOT / "runtime/kvflow-ab-baseline"
HMM = ROOT / "runtime/kvflow-hmm-confirmed"
DATA = ROOT / "datasets/synthetic/fig5-llama-1024-c64.jsonl.gz"
SHA = "57699a0090bdc86cad4446f0c78106270cd23d897e8b380701d345d7f62f4057"
MODEL = HERE / "fig5-hmm.json"


def digest(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def client():
    http = requests.Session()
    http.trust_env = False
    return http


def load():
    assert hashlib.sha256(DATA.read_bytes()).hexdigest() == SHA
    with gzip.open(DATA, "rt") as stream:
        workflows = [json.loads(s) for s in stream]
    assert len(workflows) == 64
    seen = set()
    hashes = hashlib.sha256()
    for i, flow in enumerate(workflows):
        roles = [choices[0] for choices in flow["stages"]]
        assert flow["workflow"] == i and len(roles) == len(set(roles)) == 10
        assert set(roles) == set(flow["agents"]) and not seen.intersection(roles)
        assert all(len(c) == 1 for c in flow["stages"]) and len(flow["runs"]) == 10
        seen.update(roles)
        for seq in flow["runs"]:
            assert len(seq) == 10
            for role, req in zip(roles, seq):
                prefix = flow["agents"][role]
                assert len(prefix) == 1024 and req["agent"] == role and len(req["suffix"]) == 256
                hashes.update(bytes.fromhex(digest(prefix + req["suffix"])))
    design = dict(input_file=str(DATA), source_sha256=SHA, all_6400_ordered_prompt_sha256=hashes.hexdigest(),
        file_provenance="Local seed-2025 reconstruction from paper shapes; authors' raw random tokens unavailable",
        paper="https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf",
        model="Meta-Llama-3.1-8B bfloat16", gpu="RTX 4090 24 GB, device 2", paper_gpu="H100 80 GB",
        prompt=[1024,256], generated=256, input_transform="exact on-disk prefix + exact on-disk request suffix",
        decoding="greedy/ignore EOS to exactly 256 tokens", gpu_slots=12288, hierarchical_host_gb=12,
        server_admission_cap=8, full_64_prefill_slots=81920, full_64_last_decode_slots=98240,
        measured_workflows=[0,1,2,3], measured_rounds_zero_based=[1,2], calibration_round_zero_based=0,
        policy_train="only actual completed GPU-only requests in calibration round; no measured round used",
        warmup="all participating fixed prefixes twice (1 generated token), followed by identical full calibration round",
        schedule="The four workflows begin each round together and then advance independently after each prior reply",
        baseline="Pristine graph engine receives the current position of each lane; serial aggregate graph updates",
        candidate="Frozen 22ab2619, HMM prefix lookahead, no graph updates; no batch wait or host lookahead",
        order=["gpu","kvflow","hmm","offered64-gpu"], probe="separate cold GPU-only process; first original stage of round 0 for all 64 workflows",
        metrics="mean, sample SD and p95 per ten-stage workflow latency, mean four-lane makespan, normalized mean-latency speedup over GPU-only",
        limits="Two measured rounds and four completed-workflow lanes; client responses captured nonstreaming. No TTFT estimate.")
    path = HERE / "design.json"
    if path.exists():
        assert json.loads(path.read_text()) == design
    else:
        write_json(path, design)
    return workflows


@contextmanager
def service(arm, path):
    backend = HMM if arm == "hmm" else BASE
    assert not subprocess.check_output(["git","-C",backend,"status","--porcelain"]).strip()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="2", KVFLOW_PORT=str(port), KVFLOW_CONTEXT="2048",
               KVFLOW_TOKENS="12288", KVFLOW_HOST_GIB="12", KVFLOW_LOG_LEVEL="info",
               PYTHONPATH=f"{backend}/python:{backend}:" + os.environ.get("PYTHONPATH",""))
    url = f"http://127.0.0.1:{port}"
    cmd = [str(ROOT/"scripts/serve.sh"), "Meta-Llama-3.1-8B", "gpu" if arm == "gpu" else "kvflow"]
    if arm == "hmm":
        cmd += ["--hmm-cache-model", str(MODEL), "--hmm-cache-prefix-lookahead"]
    with (path/"server.log").open("w") as log, client() as ctl:
        proc = subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, start_new_session=True, env=env)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with {proc.returncode}: {path}")
                try:
                    res = ctl.get(url+"/get_server_info", timeout=3)
                    if res.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(path)
            config = res.json()
            assert config["max_total_tokens"] == 12288 and config["max_running_requests"] == 8
            assert bool(config["enable_hierarchical_cache"]) == (arm != "gpu")
            assert bool(config.get("hmm_cache_model")) == (arm == "hmm")
            write_json(path/"server-config.json", config)
            record_policy_launch(path, proc.pid, backend)
            yield url
            write_json(path/"server-final.json", ctl.get(url+"/get_server_info",timeout=10).json())
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(30)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def generate(http, url, ids, role, count, rid, owner=None):
    payload = dict(input_ids=ids, agent_id=role, rid=rid, sampling_params=dict(
        max_new_tokens=count, temperature=0, ignore_eos=True))
    if owner is not None:
        payload["workflow_id"] = owner
    start = time.perf_counter()
    reply = http.post(url+"/generate", json=payload, timeout=360)
    reply.raise_for_status()
    body = reply.json()
    elapsed = time.perf_counter() - start
    meta = body["meta_info"]
    assert len(body["output_ids"]) == meta["completion_tokens"] == count and meta["prompt_tokens"] == len(ids)
    return dict(rid=rid, agent=role, prompt_sha256=digest(ids), output_ids=body["output_ids"],
                input_tokens=len(ids), cached_tokens=meta["cached_tokens"], finish_reason=meta["finish_reason"], e2e_s=elapsed)


class CurrentGraph:
    def __init__(self, url, flows, active):
        self.url, self.flows, self.active = url, flows, active
        self.positions = [0] * len(flows)
        self.lock = threading.Lock()
        self.tick = 0
        self.times = []

    def update(self, http, lane, stage):
        if not self.active:
            return
        with self.lock:
            self.positions[lane] = stage
            distances = {}
            for pos, flow in zip(self.positions, self.flows):
                for idx, choices in enumerate(flow["stages"]):
                    distances[choices[0]] = idx-pos if pos <= idx else 10
            buckets = defaultdict(list)
            for role, distance in distances.items():
                buckets[distance].append(role)
            start = time.perf_counter()
            res = http.post(self.url+"/v1/update", json=dict(agent_data=distances,
                         timestep_data=dict(buckets), timestep_cnt=self.tick), timeout=60)
            res.raise_for_status()
            assert res.json()["status"] == "success"
            self.times.append(time.perf_counter()-start)
            self.tick += 1


def replay_round(url, arm, flows, round_id, path, stage_count=10):
    count = len(flows)
    barrier = threading.Barrier(count+1)
    graph = CurrentGraph(url, flows, active=arm == "kvflow")
    mode = "probe" if stage_count == 1 else ("calibration" if round_id == 0 else "heldout")
    clock = time.perf_counter
    lock = threading.Lock()
    spans = []
    rows = []
    begin = clock()
    with (path/f"{mode}-{round_id}-requests.jsonl").open("x", buffering=1) as out:
        def run(lane):
            flow = flows[lane]
            owner = f"fig5-{mode}-w{flow['workflow']}-r{round_id}"
            with client() as http:
                barrier.wait()
                start = clock()
                for stage, req in enumerate(flow["runs"][round_id][:stage_count]):
                    if stage:
                        graph.update(http, lane, stage)
                    role = req["agent"]
                    ids = flow["agents"][role] + req["suffix"]
                    launched = clock()
                    row = generate(http, url, ids, role, 256, f"{owner}-s{stage}", owner)
                    row.update(workflow=flow["workflow"], round_id=round_id, stage=stage, owner=owner,
                               start_s=launched-begin, end_s=clock()-begin)
                    with lock:
                        out.write(json.dumps(row)+"\n")
                        rows.append(row)
                end = clock()
                graph.update(http, lane, 10)
                return dict(workflow=flow["workflow"], round=round_id, release_offset_s=start-begin,
                            end_s=end-begin, e2e_s=end-begin, lane_execution_s=end-start)
        with ThreadPoolExecutor(count) as pool, client() as ctl:
            workers = [pool.submit(run, lane) for lane in range(count)]
            begin = clock()  # exclude client worker construction, include initial graph HTTP
            graph.update(ctl, 0, 0)
            barrier.wait()
            spans = [f.result() for f in workers]
    # Global makespan includes the graph update at release and all bookkeeping.
    report = dict(mode=mode, round=round_id, makespan_s=clock()-begin, workflows=spans,
        graph_calls=graph.tick, graph_seconds=sum(graph.times), cached_tokens=sum(r["cached_tokens"] for r in rows))
    # The request is in flight until its synchronous HTTP response.
    events = [(r["start_s"], 1) for r in rows]+[(r["end_s"],-1) for r in rows]
    live = peak = 0
    for _, delta in sorted(events):
        live += delta
        peak = max(live,peak)
    report["observed_peak_client_inflight"] = peak
    assert peak == count
    write_json(path/f"{mode}-{round_id}-summary.json", report)
    return report


def train():
    sys.path.insert(0, str(HMM/"python/sglang/srt"))
    from hmm_shadow.agent_policy import AgentDistanceHMM
    path = HERE/"01-gpu/calibration-0-requests.jsonl"
    rows = sorted((json.loads(s) for s in path.read_text().splitlines()),key=lambda r:(r["workflow"],r["stage"]))
    assert len(rows) == 40
    sequences = [[r["agent"] for r in rows if r["workflow"] == wid] for wid in range(4)]
    assert all(len(seq) == 10 for seq in sequences)
    model = AgentDistanceHMM.fit(sequences, clones=2, iterations=20)
    model.save(MODEL, metadata=dict(calibration_file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                                   measured_rounds=[1,2], trajectories=4, requests=40))


def arm_run(label, arm, flows, probe=False):
    path = HERE / label
    path.mkdir()
    with service(arm,path) as url:
        if probe:
            reports = [replay_round(url,arm,flows,0,path,1)]
        else:
            with client() as http:
                for flow in flows:
                    for role, prefix in flow["agents"].items():
                        for repeat in range(2):
                            generate(http,url,prefix,role,1,f"warm-{role}-{repeat}")
            replay_round(url,arm,flows,0,path)
            reports = [replay_round(url,arm,flows,round_id,path) for round_id in (1,2)]
    logs = (path/"server.log").read_text(errors="replace")
    assert "Traceback (most recent call last)" not in logs
    matches = re.findall(r"(?:Prefill|Decode) batch\.[^\n]*?#running-req: (\d+)",logs)
    queues = re.findall(r"#queue-req: (\d+)", logs)
    latencies = [lane["e2e_s"] for report in reports for lane in report["workflows"]]
    result = dict(arm=arm, included_rounds=[r["round"] for r in reports],
                  measured_workflow_stages=1 if probe else 10,
                  measured_requests=len(latencies)*(1 if probe else 10),
                  latency_mean_s=statistics.mean(latencies), latency_sample_sd_s=statistics.stdev(latencies),
                  latency_p95_s=sorted(latencies)[math.ceil(.95*len(latencies))-1],
                  avg_group_makespan_s=statistics.mean(r["makespan_s"] for r in reports),
                  cached_tokens=sum(r["cached_tokens"] for r in reports),
                  scheduler_peak_running_in_log=max(map(int,matches),default=None),
                  scheduler_peak_queue_in_log=max(map(int,queues),default=None),
                  max_observed_client_inflight=max(r["observed_peak_client_inflight"] for r in reports),
                  elapsed_s=sum(r["makespan_s"] for r in reports))
    result["req_s"] = result["measured_requests"] / result["elapsed_s"]
    write_json(path/"summary.json", result)
    print(label, json.dumps(result), flush=True)
    return result


def compare():
    labels = ["01-gpu","02-kvflow","03-hmm"]
    metrics = {label:json.loads((HERE/label/"summary.json").read_text()) for label in labels}
    group = {}
    for label in labels:
        rounds = [json.loads((HERE/label/f"heldout-{i}-summary.json").read_text()) for i in (1, 2)]
        elapsed = [r["makespan_s"] for r in rounds]
        last = [max(lane["end_s"] for lane in r["workflows"]) for r in rounds]
        group[label] = dict(inclusive_round_s=elapsed, mean_s=statistics.mean(elapsed),
                            sample_sd_s=statistics.stdev(elapsed), last_completion_round_s=last,
                            last_completion_mean_s=statistics.mean(last), last_completion_sample_sd_s=statistics.stdev(last))
    for values in group.values():
        values["speedup_over_gpu_only"] = group[labels[0]]["mean_s"] / values["mean_s"]
        values["speedup_over_kvflow"] = group[labels[1]]["mean_s"] / values["mean_s"]
    pairs = {}
    for i, a in enumerate(labels):
        for b in labels[i+1:]:
            def read(label):
                rs = [json.loads(line) for round_id in (1,2) for line in
                      (HERE/label/f"heldout-{round_id}-requests.jsonl").read_text().splitlines()]
                return {r["rid"]:r for r in rs}
            left, right = read(a),read(b)
            assert len(left) == len(right) == 80 and left.keys() == right.keys()
            changed = []
            total_equal_tokens = 0
            for key in sorted(left):
                x,y = left[key],right[key]
                assert all(x[field] == y[field] for field in ("rid","workflow","stage","agent","prompt_sha256","finish_reason"))
                eq = sum(t==u for t,u in zip(x["output_ids"],y["output_ids"],strict=True))
                total_equal_tokens += eq
                if eq != 256:
                    changed.append(dict(rid=key, first_mismatch=next(i for i,(t,u) in enumerate(zip(x["output_ids"],y["output_ids"])) if t!=u), equal_token_positions=eq))
            pairs[f"{a}_vs_{b}"] = dict(equal_input_and_finish=80, exact_output_sequences=80-len(changed),
                                        equal_token_positions=total_equal_tokens, total_output_tokens=20480, changed=changed)
    report = dict(primary_group_makespan=group,
        group_clock="Common monotonic clock starts before the initial graph update; inclusive makespan ends after all four final replies and client cleanup. last_completion ends at the last workflow reply.",
        secondary_metric="Per-lane ten-stage latency (eight lanes over two synchronized runs).",
        modes=metrics, comparison=pairs, strict_all_outputs_match=all(p["exact_output_sequences"] == 80 for p in pairs.values()),
        normalized_mean_workflow_latency_speedup={arm:metrics[labels[0]]["latency_mean_s"]/m["latency_mean_s"] for arm,m in metrics.items()},
        hmm_over_kvflow_mean_workflow_speedup=metrics[labels[1]]["latency_mean_s"]/metrics[labels[2]]["latency_mean_s"])
    write_json(HERE/"comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only-lock", action="store_true")
    args = parser.parse_args()
    flows = load()
    if not args.only_lock:
        outcomes = {}
        for label, arm in (("01-gpu", "gpu"), ("02-kvflow", "kvflow"),
                           ("03-hmm", "hmm"), ("04-offered64-gpu", "gpu")):
            probe = label.startswith("04-")
            if probe and all(outcomes.values()):
                compare()
            try:
                if arm == "hmm":
                    train()
                arm_run(label, arm, flows if probe else flows[:4], probe=probe)
                outcomes[label] = True
            except Exception as exc:
                import traceback
                traceback.print_exc()
                outcomes[label] = False
                write_json(HERE/f"{label}-failure.json", dict(type=type(exc).__name__, detail=str(exc)))
        write_json(HERE/"status.json", outcomes)
        sys.exit(0 if all(outcomes.values()) else 1)
