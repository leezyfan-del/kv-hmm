"""Fixed intermediate host budget, independent A/B, then B/A only after strict parity with a 12 GB oracle."""
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RUNS=HERE.parent
PROFILE="fig4-4096-32-b2"
COHORT="heldout-host-pressure"
BASE=ROOT/"runtime/kvflow-ab-baseline"
HMM=ROOT/"runtime/kvflow-hmm-host"
MODEL=RUNS/"active-agent.json"
ORACLE=RUNS/"long-host-pressure/token-reference-12gb/01-kvflow/client/requests.jsonl"
sys.path.insert(0,str(ROOT/"scripts"))
from bench_active_hmm import make_workload,write_json
from run_active_hmm import compare


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def trie_tokens(keys):
    """Count tokens in a shared-prefix trie by lexicographic adjacent LCP."""
    total=0
    previous=[]
    for key in sorted(keys):
        common=next((j for j,(l,r) in enumerate(zip(previous,key)) if l!=r),min(len(previous),len(key)))
        total+=len(key)-common
        previous=key
    return total


def lock():
    agents,stages,runs=make_workload(PROFILE,COHORT,8)
    logged=read(ORACLE)
    inputs=[(f"{wid}-{i}",agent,ids) for wid,steps in runs for i,(stage,agent,ids) in enumerate(steps)]
    assert len(inputs)==len(logged)==80 and len(agents)==20 and len(stages)==10
    physical_keys=[]
    for (rid,agent,ids),row in zip(inputs,logged,strict=True):
        assert (rid,agent,hashlib.sha256(json.dumps(ids).encode()).hexdigest())==(row["rid"],row["agent"],row["prompt_sha256"])
        assert len(ids)==4128 and len(row["output_ids"])==32
        physical_keys.append(ids+row["output_ids"][:-1])
    metadata=json.loads((ROOT/"models/Meta-Llama-3.1-8B/config.json").read_text())
    token_bytes=2*2*metadata["num_hidden_layers"]*metadata["num_key_value_heads"]*(metadata["hidden_size"]//metadata["num_attention_heads"])
    stable=trie_tokens(agents.values())
    config=dict(profile=PROFILE,cohort=COHORT,instances=8,requests=80,input_tokens_each=4128,
                output_tokens_each=32,host_hicache_size_flag=8,host_unit="decimal GB",device=2,
                gpu_kv_slots=12288,original_graph=True,hmm_graph=False,
                original_commit=subprocess.check_output(["git","-C",str(BASE),"rev-parse","HEAD"],text=True).strip(),
                hmm_commit=subprocess.check_output(["git","-C",str(HMM),"rev-parse","HEAD"],text=True).strip(),
                hmm_flags=["--hmm-cache-prefix-lookahead","--hmm-cache-host-lookahead"],
                model_sha256=sha(MODEL),oracle=str(ORACLE),oracle_sha256=sha(ORACLE),
                workload_source_sha256=sha(ROOT/"scripts/bench_active_hmm.py"),
                runner_sha256=sha(ROOT/"scripts/run_active_hmm.py"),
                driver_sha256=sha(Path(__file__)),
                gate="Always attempt A and B independently. Only if both finish and every request ID, agent, prompt digest, output token, finish reason matches original 12 GB run, run B then A.",
                rationale="Choose one fixed intermediate capacity before benchmarking. The 6 GB original reports a host-capacity failure on this workload; the 12 GB original completes with 80 full template hits.",
                templates=len(agents),unshared_template_tokens=sum(map(len,agents.values())),
                unique_stable_template_trie_tokens=stable,kv_bytes_per_token=token_bytes,
                expected_slots_before_allocator_rounding=(8*10**9)//token_bytes,
                shortfall_before_rounding=stable-(8*10**9)//token_bytes,
                theoretical_trie_tokens_if_all_private_tails_retained_with_12gb_oracle=trie_tokens(list(agents.values())+physical_keys))
    path=HERE/"design.json"
    if path.exists() and json.loads(path.read_text())!=config:
        raise ValueError("Locked experiment would change")
    if not path.exists():
        write_json(path,config)


def audit(path,arm,rc):
    outcome=dict(arm=arm,returncode=rc,completed=False,oracle_parity=False)
    server=path/"server.log"
    if server.exists():
        log=server.read_text(errors="replace")
        m=re.search(r"device size: (\d+), host size: (\d+)",log)
        if m:
            outcome.update(observed_gpu_slots=int(m[1]),observed_host_slots=int(m[2]))
        outcome["failure_evidence"]=[line for line in log.splitlines()
                                     if re.search(r"Traceback|RuntimeError:|IndexError:|AttributeError:|AssertionError:|OutOfMemoryError:|ERROR Scheduler hit",line)][-8:]
    if rc==0 and (path/"client/summary.json").exists():
        rows,refs=read(path/"client/requests.jsonl"),read(ORACLE)
        fields=("rid","agent","prompt_sha256","finish_reason","output_ids")
        diff=[]
        for row,ref in zip(rows,refs):
            changed=[key for key in fields if row[key]!=ref[key]]
            if changed:
                diff.append(dict(rid=ref["rid"],fields=changed,output_ids=row["output_ids"],
                                 oracle_output_ids=ref["output_ids"]))
        outcome.update(completed=len(rows)==80,oracle_parity=len(rows)==len(refs) and not diff,
                       requests=len(rows),differences=diff,statistics=json.loads((path/"client/summary.json").read_text()))
    write_json(path/"oracle-check.json",outcome)
    return outcome


def arm(number,name):
    path=HERE/f"{number:02}-{name}"
    cmd=[sys.executable,str(ROOT/"scripts/run_active_hmm.py"),"run","--root",str(HERE),
         "--order",name,"--start",str(number),"--profile",PROFILE,"--cohort",COHORT,"--instances","8",
         "--device","2","--tokens","12288","--host-gb","8","--baseline-source",str(BASE),
         "--candidate-source",str(HMM),"--model",str(MODEL),
         "--candidate-flag=--hmm-cache-prefix-lookahead","--candidate-flag=--hmm-cache-host-lookahead"]
    if path.exists():
        raise RuntimeError(f"existing arm {path}")
    with (HERE/f"{number:02}-{name}.stdout.log").open("w") as out:
        rc=subprocess.run(cmd,cwd=ROOT,stdout=out,stderr=subprocess.STDOUT).returncode
    outcome=audit(path,name,rc)
    print(name,number,rc,outcome["completed"],outcome["oracle_parity"],flush=True)
    return outcome


if __name__=="__main__":
    lock()
    a=arm(1,"kvflow")
    b=arm(2,"hmm")
    repeat=all(r["completed"] and r["oracle_parity"] for r in (a,b))
    result=dict(first_comparison=[a,b],reverse_permitted=repeat)
    write_json(HERE/"gate.json",result)
    if repeat:
        later=[arm(3,"hmm"),arm(4,"kvflow")]
        result["reverse_comparison"]=later
        if all(r["completed"] and r["oracle_parity"] for r in later):
            result["paired_metrics"]=compare(sorted(HERE.glob("[0-9][0-9]-*/")))
    write_json(HERE/"result.json",result)
