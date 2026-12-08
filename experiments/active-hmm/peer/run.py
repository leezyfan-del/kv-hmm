"""Local serial PEER reconstruction on public FinQA questions and role templates."""
import hashlib
import json
import math
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests
import yaml
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
SOURCE = ROOT/"runtime/kvflow-hmm-template"
sys.path.insert(0, str(ROOT/"scripts"))
import run_active_hmm as runner
from bench_active_hmm import write_json
sys.path.insert(0, str(SOURCE/"python/sglang/srt"))
from hmm_shadow.agent_policy import AgentDistanceHMM

ROLES = ("planning", "executing", "expressing", "reviewing")
DATA = ROOT/"datasets/peer"
MODEL = ROOT/"models/Meta-Llama-3.1-8B"
POLICY = HERE/"peer-agent.json"
ROLE_DATE = "2024-07-04"  # Fix the date to the corpus version for replay.
LIMIT = 64
TRAIN = range(0,8)
TEST = range(8,14)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def graph_update(session, url, step, tick):
    distances={name: i-step if i>=step else len(ROLES) for i,name in enumerate(ROLES)}
    groups={}
    for name, d in distances.items():
        groups.setdefault(d,[]).append(name)
    r=session.post(url+"/v1/update", json=dict(agent_data=distances,timestep_data=groups,
                                              timestep_cnt=tick),timeout=60)
    r.raise_for_status()
    if r.json().get("status")!="success":
        raise RuntimeError(r.text)


def render(template, role, question, outputs):
    context=""
    if role=="executing":
        context="当前问题的规划输出：\n"+outputs["planning"]
    elif role=="expressing":
        context="执行角色对当前问题的分析：\n"+outputs["executing"]
    prompt=template.format(input=question, background=context, date=ROLE_DATE,
                           chat_history="",expressing_result=outputs.get("expressing",""))
    return prompt+"\n\n回答："


def request(session,url,payload):
    begin=time.perf_counter()
    first=None
    tokens=[]
    last={}
    with session.post(url+"/generate",json=payload,stream=True,timeout=120) as reply:
        reply.raise_for_status()
        for line in reply.iter_lines(chunk_size=1):
            if not line.startswith(b"data: ") or line==b"data: [DONE]":
                continue
            event=json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event["error"])
            chunk=event["output_ids"]
            if first is None and chunk:
                first=time.perf_counter()
            tokens.extend(chunk)
            last=event["meta_info"]
    elapsed=time.perf_counter()-begin
    if first is None or last.get("id")!=payload["rid"] or not 0<len(tokens)<=LIMIT:
        raise ValueError(f"Incomplete response for {payload['rid']}: {last}")
    if len(tokens)!=last["completion_tokens"] or not last.get("finish_reason"):
        raise ValueError(f"Invalid completion metadata for {payload['rid']}: {last}")
    return dict(output_ids=tokens,ttft_s=first-begin,e2e_s=elapsed,
                cached_tokens=last.get("cached_tokens",0),finish_reason=last["finish_reason"])


def replay(args):
    args.out.mkdir()
    training=(args.cohort=="train")
    indexes=TRAIN if training else TEST
    tok=AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
    templates={}
    for name in ROLES:
        raw=yaml.safe_load((DATA/"templates"/f"{name}.yaml").read_text())
        templates[name]="\n\n".join(raw[k].rstrip() for k in ("introduction","target","instruction"))
    questions=[json.loads(line)["text"] for line in (DATA/"v20240704/FinQA.jsonl").read_text().splitlines() if line.strip()]
    assert len(questions)==100 and not ({questions[i] for i in TRAIN}&{questions[i] for i in TEST})
    rows=[]
    with requests.Session() as session, (args.out/"requests.jsonl").open("w",buffering=1) as out:
        session.trust_env=False
        cfg=session.get(args.url+"/get_server_info",timeout=60);cfg.raise_for_status()
        cfg=cfg.json();write_json(args.out/"server-config.json",cfg)
        boot=session.post(args.url+"/generate",json=dict(input_ids=[31997,31999],agent_id="warmup",
                        sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=120)
        boot.raise_for_status()
        begin=time.perf_counter()
        for index in indexes:
            q=questions[index];wid=f"peer-{args.cohort}-{index+1:03}";outputs={}
            for step,role in enumerate(ROLES):
                text=render(templates[role],role,q,outputs)
                ids=tok.encode(text,add_special_tokens=True)
                if len(ids)+LIMIT>cfg["context_length"]:
                    raise RuntimeError(f"Prompt overruns fixed context budget: {wid}, {role}, {len(ids)}")
                rid=f"{wid}-{role}"
                payload=dict(workflow_id=wid,rid=rid,agent_id=role,input_ids=ids,stream=True,
                             sampling_params=dict(temperature=0,max_new_tokens=LIMIT,ignore_eos=False))
                step_start=time.perf_counter()
                if args.graph:
                    graph_update(session,args.url,step,len(rows))
                graph_s=time.perf_counter()-step_start if args.graph else 0.
                result=request(session,args.url,payload)
                raw_text=tok.decode(result["output_ids"],skip_special_tokens=True,
                                    clean_up_tokenization_spaces=False)
                outputs[role]=raw_text
                row=dict(rid=rid,workflow_id=wid,finqa_line=index+1,agent=role,stage=step,
                         question=q,prompt=text,input_ids=ids,output_text=raw_text,
                         prompt_sha256=sha(json.dumps(ids).encode()),graph_s=graph_s,
                         step_s=time.perf_counter()-step_start,**result)
                rows.append(row);out.write(json.dumps(row,ensure_ascii=False)+"\n")
        wall=time.perf_counter()-begin
    summary=dict(cohort=args.cohort, workflow_count=len(indexes), requests=len(rows),
                 graph_updates=len(rows) if args.graph else 0, elapsed_s=wall,req_s=len(rows)/wall,
                 output_tokens_s=sum(len(r["output_ids"]) for r in rows)/wall,
                 cached_tokens=sum(r["cached_tokens"] for r in rows),
                 prompt_tokens=sum(len(r["input_ids"]) for r in rows),
                 generated_tokens=sum(len(r["output_ids"]) for r in rows),
                 finish_types={kind:sum(r["finish_reason"]["type"]==kind for r in rows)
                               for kind in sorted({r["finish_reason"]["type"] for r in rows})},
                 min_prompt=min(len(r["input_ids"]) for r in rows),max_prompt=max(len(r["input_ids"]) for r in rows))
    summary["graph_mean_ms"]=1000*statistics.mean(r["graph_s"] for r in rows)
    for name in ("ttft","e2e","step","step_ttft"):
        v=sorted((r["ttft_s"]+r["graph_s"] if name=="step_ttft" else r[name+"_s"])*1000 for r in rows)
        summary[name+"_p50_ms"]=statistics.median(v);summary[name+"_p95_ms"]=v[math.ceil(.95*len(v))-1]
    write_json(args.out/"summary.json",summary)
    print(json.dumps(summary),flush=True)


def conditions(directory,cohort,arm):
    args=SimpleNamespace(profile="branch",cohort=cohort,instances=8 if cohort=="train" else 6,
                         candidate_source=SOURCE,baseline_source=ROOT/"runtime/kvflow-ab-baseline",
                         candidate_flag=["--hmm-cache-prefix-lookahead"],device="2",tokens=1536,
                         log_level="info",audit=False,audit_waits=False,instance_offset=0,
                         markov_model=None,model=POLICY)
    with patch.object(runner,"replay",replay):
        runner.serve_one(args,arm,directory)


def fit():
    path=HERE/"train/client/requests.jsonl"
    runs={}
    for line in path.read_text().splitlines():
        row=json.loads(line);runs.setdefault(row["workflow_id"],[]).append(row["agent"])
    if len(runs)!=len(TRAIN) or any(len(r)!=len(ROLES) for r in runs.values()):
        raise ValueError("training HTTP traces incomplete")
    model=AgentDistanceHMM.fit(runs.values(),clones=2,iterations=20)
    model.save(POLICY,metadata=dict(training_http_log_sha256=sha(path.read_bytes()),
               training_workflows=list(runs),observations=sum(map(len,runs.values())),iterations=20))


if __name__=="__main__":
    plan=dict(source_manifest_sha256=sha((DATA/"manifest.json").read_bytes()),
              finqa_sha256=sha((DATA/"v20240704/FinQA.jsonl").read_bytes()),
              role_templates_sha256={role:sha((DATA/"templates"/f"{role}.yaml").read_bytes()) for role in ROLES},
              train_finqa_lines=[i+1 for i in TRAIN],heldout_finqa_lines=[i+1 for i in TEST],roles=ROLES,
              date_field=ROLE_DATE,max_new_tokens=LIMIT,temperature=0,stop_at_eos=True,
              retrieval=False,context_length=1536,kv_pool_tokens=1536,
              clipping="No source clipping: fail on context overflow. Generated responses capped at 64 new tokens.",
              schedule="one role call in fixed order; execution consumes planning; expression consumes execution; review consumes expression")
    write_json(HERE/"design.json",plan)
    if not (HERE/"train").exists():
        conditions(HERE/"train","train","kvflow-no-graph")
    fit()
    measured=[]
    for i,arm in enumerate(("kvflow","hmm","hmm","kvflow"),1):
        dest=HERE/f"{i:02}-{arm}"
        if not dest.exists():
            conditions(dest,"test",arm)
        measured.append(dest)
        if i in (2,4):
            try:
                report=runner.compare(measured)
            except ValueError as exc:
                report=dict(equal_requests_outputs_finish_reasons_and_budgets=False,error=str(exc),
                            strict_check="Natural cascades regenerated independently on both arms")
            write_json(HERE/("paired.json" if i==2 else "comparison.json"),report)
