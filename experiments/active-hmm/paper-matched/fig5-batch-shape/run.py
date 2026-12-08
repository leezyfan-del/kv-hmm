"""Independent concurrent Fig.5 lanes with a shared, shape-controlled native scheduler."""
import argparse
from collections import Counter
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import statistics
import subprocess
import time


HERE = Path(__file__).resolve().parent
FIG = HERE.parent / "fig5"
ROOT = FIG.parents[3]
spec = importlib.util.spec_from_file_location("fig5_original", FIG / "run.py")
fig = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fig)
ARMS = {"kvflow": "02-kvflow", "graph": "02-kvflow", "hmm": "03-hmm"}
LOG_PREFILL = re.compile(r"Prefill batch\. #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)")
LOG_DECODE = re.compile(r"Decode batch\. #running-req: (\d+).*?cuda graph: (True|False)")
MODES = ("graph-b4", "hmm-b4", "kvflow-b4", "graph-eager", "hmm-eager", "kvflow-eager")


def read(path):
    return json.loads(path.read_text())


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def command(label,port):
    arm,mode=label.split("-")
    launch = read(FIG / ARMS["hmm" if arm=="graph" else arm] / "launch.json")
    tree = Path(launch["source_tree"])
    checkout = subprocess.check_output(["git","-C",tree,"rev-parse","HEAD"],text=True).strip()
    assert checkout == launch["source_commit"]
    assert not subprocess.check_output(["git","-C",tree,"status","--porcelain"])
    cmd = launch["command"].copy()
    if arm=="graph":
        i=cmd.index("--hmm-cache-model"); del cmd[i:i+2]
        cmd.remove("--hmm-cache-prefix-lookahead")
    for key,value in {"--chunked-prefill-size":"256","--port":str(port)}.items():
        assert cmd.count(key)==1
        cmd[cmd.index(key)+1]=value
    assert cmd.count("--disable-cuda-graph")==1
    if mode=="b4":
        cmd.remove("--disable-cuda-graph")
    cmd += ["--cuda-graph-bs","4","--cuda-graph-max-bs","4"]
    return tree,cmd,checkout


def input_contract():
    flows=fig.load()
    assert fig.SHA==digest(fig.DATA)
    training = read(fig.MODEL)["metadata"]
    assert training["sha256"] == digest(FIG/"01-gpu/calibration-0-requests.jsonl")
    assert training["trajectories"]==4 and training["requests"]==40
    launches={name:command(name,18000)[1] for name in MODES}
    for mode in ("b4", "eager"):
        graph=launches[f"kvflow-{mode}"].copy()
        active=launches[f"hmm-{mode}"].copy()
        i=active.index("--hmm-cache-model");del active[i:i+2]
        active.remove("--hmm-cache-prefix-lookahead")
        assert graph==active==launches[f"graph-{mode}"]
        assert command(f"graph-{mode}",18000)[0] == command(f"hmm-{mode}",18000)[0]
    oldrows={}
    cached={}
    for a in ("kvflow","hmm"):
        oldrows[a]=[r for ri in (1,2) for r in rows(FIG/ARMS[a]/f"heldout-{ri}-requests.jsonl")]
        for r in oldrows[a]:
            w,s,ri=r["workflow"],r["stage"],r["round_id"]
            req=flows[w]["runs"][ri][s]
            assert fig.digest(flows[w]["agents"][req["agent"]]+req["suffix"])==r["prompt_sha256"]
        cached[a]=dict(Counter(r["cached_tokens"] for r in oldrows[a]))
        assert cached[a]=={1024:80}
    comparison = read(FIG/"comparison.json")["comparison"]["02-kvflow_vs_03-hmm"]
    positions=Counter(r["first_mismatch"]+1 for r in comparison["changed"])
    hist={}
    for arm in ("kvflow","hmm"):
        dir=ARMS[arm]
        log=(FIG/dir/"server.log").read_text()
        hist[arm]=dict(prefill_real_batch_sizes=dict(Counter(int(x) for x,_,_ in LOG_PREFILL.findall(log))),
                       sampled_decode_real_sizes=dict(Counter(int(x) for x,_ in LOG_DECODE.findall(log))))
    return flows[:4],dict(trace_sha256=fig.SHA,policy_sha256=digest(fig.MODEL),
          model_training_round=0,measured_original_instances=[0,1,2,3],rounds=[1,2],
          complete_workflows_per_round=4,stages=10,input_per_call=[1024,256],output_per_call=256,
          historical_first_difference_one_based=dict(positions),historical_cache_hits=cached,
          historical_all_log_batch_histograms=hist,role_model_trained_on_separate_round=True,
          equal_launch_flags_except_role_policy=True,graph_and_hmm_share_frozen_scheduler_commit=command("graph-b4",18000)[2],pristine_graph_commit=command("kvflow-b4",18000)[2],historical_prefill_match_covariate="Each request initially returned 1024 cached tokens; physical device/host location is not separately exposed in those records.",
          commands=launches)


@contextmanager
def service(label,path,device):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0));port=sock.getsockname()[1]
    tree,cmd,sha=command(label,port)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),PYTHONPATH=f"{tree}/python:{tree}:"+os.environ.get("PYTHONPATH",""))
    url=f"http://127.0.0.1:{port}"
    with (path/"server.log").open("w") as log, fig.client() as ctl:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            start=time.monotonic()
            while time.monotonic()-start<300:
                if proc.poll() is not None:
                    raise RuntimeError(f"Startup failed for {path}")
                try:
                    res=ctl.get(url+"/get_server_info",timeout=2)
                    if res.ok:break
                except fig.requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError(path)
            cfg=res.json()
            assert cfg["chunked_prefill_size"]==256 and cfg["max_total_tokens"]==12288 and cfg["max_running_requests"]==8
            assert cfg["hicache_size"]==12 and cfg["cuda_graph_bs"]==[4] and cfg["cuda_graph_max_bs"]==4
            assert cfg["disable_cuda_graph"]==(label.endswith("eager")) and not cfg["disable_cuda_graph_padding"]
            assert bool(cfg.get("hmm_cache_model"))==label.startswith("hmm")
            fig.write_json(path/"server-config.json",cfg)
            fig.record_policy_launch(path,proc.pid,tree)
            yield url
            fig.write_json(path/"server-final.json",ctl.get(url+"/get_server_info",timeout=30).json())
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def measure(label,path,device,flows,round_ids):
    path.mkdir(parents=True,exist_ok=False)
    arm,mode=label.split("-")
    live_policy="kvflow" if arm in ("graph","kvflow") else "hmm"
    debug={}
    with service(label,path,device) as url:
        with fig.client() as http:
            for flow in flows:
                for role,prefix in flow["agents"].items():
                    for n in range(2):fig.generate(http,url,prefix,role,1,f"warm-{role}-{n}")
        fig.replay_round(url,live_policy,flows,0,path)
        for ri in round_ids:
            logfile=path/"server.log"
            with logfile.open("rb") as log:
                log.seek(0,2)
                wave=fig.replay_round(url,live_policy,flows,ri,path)
                native=log.read().decode(errors="replace")
            items=rows(path/f"heldout-{ri}-requests.jsonl")
            common=Counter((int(k),int(t),int(c)) for k,t,c in LOG_PREFILL.findall(native))
            modes=Counter((int(k),v) for k,v in LOG_DECODE.findall(native))
            peak=max((k for k,_ in modes),default=0)
            shape=(common=={(1,256,1024):40} and peak==4 and wave["observed_peak_client_inflight"]==4
                   and len(items)==40 and all(r["cached_tokens"]==1024 for r in items)
                   and all(flag==str(mode=="b4") for _,flag in modes))
            debug[ri]=dict(log_prefills={str(k):v for k,v in common.items()},sampled_decode={str(k):v for k,v in modes.items()},
                           measured_peak_client_inflight=wave["observed_peak_client_inflight"],real_decode_peak=peak,
                           expected_prefill_and_decode_verified=shape,inclusive_round_s=wave["makespan_s"],
                           cached_tokens=wave["cached_tokens"])
    log=(path/"server.log").read_text(errors="replace")
    capture=bool(re.search(r"Capture cuda graph bs \[4\]",log,re.I))
    fig.write_json(path/"shape.json",dict(label=label,captured_only_4=capture,rounds=debug,
                   launch_matches=(capture==(mode=="b4"))))
    print(label,debug,flush=True)


def compare(path, labels, rounds):
    results={}
    for a in labels:
        measurements=read(path/a/"shape.json")
        log_ok=measurements["launch_matches"] and all(v["expected_prefill_and_decode_verified"] for v in measurements["rounds"].values())
        rs=[r for ri in rounds for r in rows(path/a/f"heldout-{ri}-requests.jsonl")]
        keyed={r["rid"]:r for r in rs}
        assert len(keyed)==len(rounds)*40
        old=[r for ri in rounds for r in rows(FIG/ARMS[a.split("-")[0]]/f"heldout-{ri}-requests.jsonl")]
        assert all(r["prompt_sha256"]==keyed[r["rid"]]["prompt_sha256"] and r["finish_reason"]==keyed[r["rid"]]["finish_reason"] for r in old)
        results[a]=dict(outputs=keyed,native_shapes=log_ok,
                       historical_same_policy_equal_outputs=sum(keyed[r["rid"]]["output_ids"]==r["output_ids"] for r in old),
                       makespan_s=statistics.mean([v["inclusive_round_s"] for v in measurements["rounds"].values()]))
    comparisons={}
    import itertools
    for a,b in itertools.combinations(labels,2):
        l,r=results[a],results[b];changed=[];positions=0
        for rid,x in l["outputs"].items():
            y=r["outputs"][rid]
            assert all(x[k]==y[k] for k in ("agent","stage","workflow","prompt_sha256","input_tokens","finish_reason"))
            assert len(x["output_ids"])==len(y["output_ids"])==256
            pairs=list(zip(x["output_ids"],y["output_ids"],strict=True))
            positions+=sum(u==v for u,v in pairs)
            if x["output_ids"]!=y["output_ids"]:changed.append(dict(rid=rid,first_different_token=next(i for i,(u,v) in enumerate(pairs,1) if u!=v)))
        comparisons[f"{a} / {b}"]=dict(ratio=l["makespan_s"]/r["makespan_s"],unchanged=len(l["outputs"])-len(changed),
              identical_token_positions=positions,changed=changed,equal_outputs=not changed,
              both_layout_checks_pass=l["native_shapes"] and r["native_shapes"])
    for m in results.values():del m["outputs"]
    fig.write_json(path/"comparison.json",dict(arms=results,pairs=comparisons))
    print(json.dumps(comparisons),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cpu-check",action="store_true");p.add_argument("--device",type=int,default=0)
    p.add_argument("--out",type=Path,default=HERE/"measured")
    p.add_argument("--arms",nargs="+",choices=MODES,default=list(MODES[:2]))
    p.add_argument("--rounds",type=int,choices=(1,2),default=2)
    args=p.parse_args()
    flows,contract=input_contract()
    if args.cpu_check:
        fig.write_json(HERE/"cpu-check.json",contract)
        print("CPU input, training split, commands, and historical shape checks passed.")
    else:
        args.out.mkdir(parents=True,exist_ok=False)
        round_ids=list(range(1,args.rounds+1))
        fig.write_json(args.out/"design.json",dict(**contract,measured_rounds=round_ids,order=args.arms,device=args.device))
        for arm in args.arms:measure(arm,args.out/arm,args.device,flows,round_ids)
        compare(args.out,args.arms,round_ids)
