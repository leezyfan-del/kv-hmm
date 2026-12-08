"""A locked two-cohort PEER comparison of ordinary graph KVFlow and HMM with complete tails."""
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pynvml as nv

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location("peer_experiment",HERE.parent/"run.py")
peer=importlib.util.module_from_spec(spec);spec.loader.exec_module(peer)
runner=peer.runner
ORDER=("kvflow","hmm","hmm","kvflow")
COHORTS=(("fresh-015-020",list(range(14,20))),("replicate-009-014",list(range(8,14))))
FLAGS=["--hmm-cache-prefix-lookahead","--hmm-cache-keep-tails"]


def quantile(values,p):
    ordered=sorted(values)
    return ordered[math.ceil(p*len(ordered))-1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def lock_design():
    config=dict(protocol="PEER retain all private tails; no changes to inference sampling or phase training",
                baseline="runtime/kvflow-ab-baseline @ 1224da8",
                candidate="runtime/kvflow-hmm-template @ d258e33",candidate_flags=FLAGS,
                run_order=list(ORDER),cohort_order={name:[i+1 for i in rows] for name,rows in COHORTS},
                finqa_sha256=digest(peer.DATA/"v20240704/FinQA.jsonl"),
                role_template_sha256={r:digest(peer.DATA/"templates"/(r+".yaml")) for r in peer.ROLES},
                model_sha256=digest(peer.POLICY),train_log_sha256=digest(peer.HERE/"train/client/requests.jsonl"),
                parent_driver_sha256=digest(peer.HERE/"run.py"),driver_sha256=digest(Path(__file__)),
                inference_model="Meta-Llama-3.1-8B",gpu=2,role_order=peer.ROLES,context=1536,
                pool_tokens=1536,seed=2025,temperature=0,generation_cap=peer.LIMIT,stop_on_eos=True,
                telemetry_sample_interval_seconds=.25,graph="One graph update per request on KVFlow only",
                timing="Token receive times from SSE origin; intra-event spacing is not observable for aggregated chunks.",
                endpoints=["req/s","output token/s","cached_tokens","TTFT with and without graph","E2E",
                           "per-request mean generation interval after first token","inter-event interval quantiles",
                           "raw GPU utilization, power, temperature, memory/SM clocks and host/cgroup CPU pressure"])
    path=HERE/"design.json"
    if path.exists() and json.loads(path.read_text())!=json.loads(json.dumps(config)):
        raise ValueError("existing locked design differs")
    if not path.exists():
        peer.write_json(path,config)


def psi(path):
    lines=path.read_text().splitlines()
    row=next(line for line in lines if line.startswith("some "))
    fields=dict(field.split("=") for field in row.split()[1:])
    return float(fields["avg10"]),int(fields["total"])


class Telemetry:
    def __init__(self,path):
        self.path=path
        self.stop=threading.Event()
        self.thread=threading.Thread(target=self.record,name="peer-telemetry")
        self.error=None

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self,*exc):
        self.stop.set();self.thread.join(timeout=5)
        if self.error and exc[0] is None:
            raise RuntimeError("telemetry failed") from self.error

    def record(self):
        try:
            nv.nvmlInit()
            gpu=nv.nvmlDeviceGetHandleByIndex(2)
            with self.path.open("w",buffering=1) as f:
                while True:
                    now=time.monotonic()
                    host10,ht=psi(Path("/proc/pressure/cpu"))
                    cg10,ct=psi(Path("/sys/fs/cgroup/cpu.pressure"))
                    cpu=list(map(int,Path("/proc/stat").read_text().splitlines()[0].split()[1:9]))
                    cg=dict(l.split() for l in Path("/sys/fs/cgroup/cpu.stat").read_text().splitlines())
                    u=nv.nvmlDeviceGetUtilizationRates(gpu)
                    data=dict(time_monotonic=now,sm_mhz=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_SM),
                              memory_mhz=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_MEM),
                              power_w=nv.nvmlDeviceGetPowerUsage(gpu)/1000,
                              temperature_c=nv.nvmlDeviceGetTemperature(gpu,nv.NVML_TEMPERATURE_GPU),
                              gpu_util_pct=u.gpu,memory_util_pct=u.memory,
                              cpu_host_some_avg10=host10,cpu_host_stall_us=ht,
                              cpu_cgroup_some_avg10=cg10,cpu_cgroup_stall_us=ct,
                              cpu_host_total_jiffies=sum(cpu),cpu_host_idle_jiffies=cpu[3]+cpu[4],
                              cpu_cgroup_usage_us=int(cg["usage_usec"]),load1=os.getloadavg()[0])
                    f.write(json.dumps(data)+"\n")
                    if self.stop.wait(max(0.,.25-(time.monotonic()-now))):
                        break
            nv.nvmlShutdown()
        except Exception as exc:
            self.error=exc


def timed_generate(session,url,payload):
    begin=time.monotonic();ids=[];chunks=[];last={}
    with session.post(url+"/generate",json=payload,stream=True,timeout=120) as reply:
        reply.raise_for_status()
        for line in reply.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line==b"data: [DONE]":
                continue
            event=json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            chunk=event["output_ids"];last=event["meta_info"]
            if chunk:
                chunks.append(dict(received_s=time.monotonic()-begin,count=len(chunk)))
                ids.extend(chunk)
    end=time.monotonic()
    if not chunks or last.get("id")!=payload["rid"] or not 0<len(ids)<=peer.LIMIT:
        raise ValueError(f"invalid generation for {payload['rid']}")
    if len(ids)!=last["completion_tokens"] or not last.get("finish_reason"):
        raise ValueError(f"completion metadata mismatch for {payload['rid']}")
    decode_mean=(chunks[-1]["received_s"]-chunks[0]["received_s"])/(len(ids)-1) if len(ids)>1 else None
    return dict(output_ids=ids,ttft_s=chunks[0]["received_s"],e2e_s=end-begin,
                cached_tokens=last["cached_tokens"],finish_reason=last["finish_reason"],
                send_monotonic=begin,done_monotonic=end,
                mean_after_first_s=decode_mean,token_events=chunks)


def summarize(path):
    rows=[json.loads(l) for l in (path/"client/requests.jsonl").read_text().splitlines()]
    start=rows[0]["send_monotonic"]-rows[0]["graph_s"];end=rows[-1]["done_monotonic"]
    samples=[json.loads(l) for l in (path/"telemetry.jsonl").read_text().splitlines()]
    active=[s for s in samples if start<=s["time_monotonic"]<=end]
    if len(active)<2:
        raise ValueError("insufficient measured-window resource samples")
    first,last=active[0],active[-1];seconds=last["time_monotonic"]-first["time_monotonic"]
    resources={}
    for field in ("sm_mhz","memory_mhz","power_w","temperature_c","gpu_util_pct","memory_util_pct","load1"):
        values=[s[field] for s in active]
        resources[field]=dict(mean=statistics.mean(values),p50=statistics.median(values),
                              p95=quantile(values,.95),min=min(values),max=max(values))
    jiffies=last["cpu_host_total_jiffies"]-first["cpu_host_total_jiffies"]
    resources.update(cpu_host_busy_pct=100*(1-(last["cpu_host_idle_jiffies"]-first["cpu_host_idle_jiffies"])/jiffies),
                     cpu_host_psi_some_pct=(last["cpu_host_stall_us"]-first["cpu_host_stall_us"])/(seconds*1e4),
                     cpu_cgroup_psi_some_pct=(last["cpu_cgroup_stall_us"]-first["cpu_cgroup_stall_us"])/(seconds*1e4),
                     cpu_cgroup_mean_cores=(last["cpu_cgroup_usage_us"]-first["cpu_cgroup_usage_us"])/(seconds*1e6))
    request_means=[r["mean_after_first_s"]*1000 for r in rows if r["mean_after_first_s"] is not None]
    gaps=[(b["received_s"]-a["received_s"])*1000 for r in rows for a,b in zip(r["token_events"],r["token_events"][1:])]
    metrics=dict(samples=len(active),window_seconds=end-start,resources=resources,
                 mean_decode_ms=statistics.mean(request_means),p50_request_mean_decode_ms=statistics.median(request_means),
                 p95_request_mean_decode_ms=quantile(request_means,.95),p50_inter_event_ms=statistics.median(gaps),
                 p95_inter_event_ms=quantile(gaps,.95),p99_inter_event_ms=quantile(gaps,.99),
                 aggregate_token_events=sum(e["count"]>1 for r in rows for e in r["token_events"]),
                 intervals_observed=len(gaps),requests_with_decode_interval=len(request_means),
                 first_graph_s=rows[0]["graph_s"])
    peer.write_json(path/"diagnostics.json",metrics)


def run_arm(name,indices,arm,path):
    args=SimpleNamespace(profile="branch",cohort=name,instances=len(indices),candidate_source=peer.SOURCE,
                         baseline_source=peer.ROOT/"runtime/kvflow-ab-baseline",candidate_flag=FLAGS,
                         device="2",tokens=1536,log_level="info",audit=False,audit_waits=False,
                         instance_offset=0,markov_model=None,model=peer.POLICY)
    def replay(cfg):
        with Telemetry(path/"telemetry.jsonl"), patch.object(peer,"TEST",indices), patch.object(peer,"request",timed_generate):
            peer.replay(cfg)
    with patch.object(runner,"replay",replay):
        runner.serve_one(args,arm,path)
    summarize(path)


def compare_complete(folder,paths):
    compare=runner.compare(paths)
    rows={p.name:[json.loads(l) for l in (p/"client/requests.jsonl").read_text().splitlines()] for p in paths}
    ref=next(iter(rows.values()))
    for records in rows.values():
        if [(r["question"],r["prompt"],r["input_ids"],r["output_ids"],r["finish_reason"]) for r in records]!=[
                (r["question"],r["prompt"],r["input_ids"],r["output_ids"],r["finish_reason"]) for r in ref]:
            raise ValueError("raw prompt or output text/IDs differ")
    diag={p.name:json.loads((p/"diagnostics.json").read_text()) for p in paths}
    compare["raw_prompts_and_token_ids_verified"]=True
    compare["resources_and_token_timing"]=diag
    target=folder/("paired.json" if len(paths)==2 else "comparison.json")
    peer.write_json(target,compare)


if __name__=="__main__":
    lock_design()
    for name,indices in COHORTS:
        folder=HERE/name
        folder.mkdir(exist_ok=True)
        paths=[]
        for i,arm in enumerate(ORDER,1):
            p=folder/f"{i:02}-{arm}"
            if not p.exists():
                run_arm(name,indices,arm,p)
            if not (p/"diagnostics.json").is_file():
                raise ValueError(f"incomplete arm: {p}")
            paths.append(p)
            if i in (2,4):
                try:
                    compare_complete(folder,paths)
                except ValueError as e:
                    peer.write_json(folder/("paired.json" if i==2 else "comparison.json"),
                                    dict(strict_parity=False,error=str(e),runs=list(map(str,paths))))
