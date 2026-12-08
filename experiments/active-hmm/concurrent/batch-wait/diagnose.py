"""Greedy-token determinism across batch shapes on the untouched KVFlow baseline."""
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT/"scripts"))
import run_active_hmm as runner
from bench_active_hmm import make_workload, write_json


def diagnose(args):
    args.out.mkdir()
    agents, _, runs = make_workload("branch", "heldout-concurrent-v1", 4)
    singles = [(3,8,2,9)]
    output=[]
    with requests.Session() as session:
        session.trust_env=False
        # This revision initializes its TokenizerManager receive loop on generation.
        # With --skip-server-warmup a first-request /flush_cache can wait forever.
        bootstrap = session.post(args.url+"/generate", json=dict(input_ids=[31999,31999],
            agent_id="bootstrap", sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=90)
        bootstrap.raise_for_status()
        for own_i, own_step, twin_i, twin_step in singles:
            target=runs[own_i][1][own_step]
            companion=runs[twin_i][1][twin_step]
            rid=f"{runs[own_i][0]}-{own_step}"
            for warm in (False, True):
                for size in (1, 2, 3):
                    trial=f"diag-{own_i}-{own_step}-{int(warm)}-{size}"
                    # Original KVFlow's flush creates a new tree root but retains
                    # agent-manager node sets. Fresh labels isolate those stale references.
                    flush=session.get(args.url+"/flush_cache",timeout=60)
                    flush.raise_for_status()
                    if warm:
                        for _,agent,_ in (target,companion):
                            res=session.post(args.url+"/generate",json=dict(input_ids=agents[agent],
                                agent_id=f"{trial}-warm-{agent}",sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=90)
                            res.raise_for_status()
                    prompt=target[2] if size==1 else [target[2],companion[2]]
                    if size==3: prompt=list(reversed(prompt))
                    response=session.post(args.url+"/generate",json=dict(
                        input_ids=prompt,agent_id=trial,return_logprob=True,top_logprobs_num=5,
                        sampling_params=dict(max_new_tokens=8,ignore_eos=True,temperature=0)),timeout=90)
                    response.raise_for_status()
                    decoded=response.json()
                    row=decoded if size==1 else decoded[int(size==3)]
                    scores=row["meta_info"]["output_top_logprobs"]
                    output.append(dict(rid=rid,size=min(size,2),target_batch_index=int(size==3),warm=warm,output_ids=row["output_ids"],
                                       cached_tokens=row["meta_info"]["cached_tokens"],
                                       top_logprobs=[[[s[1],s[0]] for s in choices] for choices in scores]))
                    write_json(args.out/"logprobs.json",output)


if __name__=="__main__":
    args=SimpleNamespace(profile="branch",cohort="numerical-diagnostic",instances=2,
                         baseline_source=ROOT/"runtime/kvflow-ab-baseline",device="1",
                         candidate_source=ROOT/"runtime/kvflow-hmm-v1-full",candidate_flag=[],
                         tokens=3072,log_level="info",audit=False,audit_waits=False,instance_offset=0,markov_model=None,model=None)
    with patch.object(runner,"replay",diagnose):
        runner.serve_one(args,"kvflow",HERE/"batch-wait/clean-numerics")
