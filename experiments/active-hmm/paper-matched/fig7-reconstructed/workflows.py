"""Real four-turn PEER client for independently generated agent templates."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from statistics import mean, median
import sys
import threading
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fig7-128"))
import workload as old

ROOT=old.ROOT
DATA=ROOT/"datasets/peer/reconstructed"
ROLES=old.ROLES
READ=lambda p:json.loads(p.read_text())
CORE=("rid","workflow_id","instance","finqa_line","question_line_sha256","question","stage","role","agent","template_id",
      "fixed_prompt_sha256","prompt","input_ids","prompt_sha256","output_text","output_ids","finish_reason")


def read_templates():
    raw=(DATA/"generated.jsonl").read_bytes()
    assert old.digest(raw)==READ(DATA/"generated-manifest.json")["generated_sha256"]
    rows=[json.loads(l) for l in raw.splitlines()]
    selected=[json.loads(l) for l in (DATA/"selection.jsonl").read_bytes().splitlines()]
    assert len(rows)==len({r["template_id"] for r in rows})==512
    for row,choice in zip(rows,selected,strict=True):
        assert all(row[k]==v for k,v in choice.items())
        assert row["fixed_prompt"]==row["fixed_header"]+row["generated_text"]+"\n\n用户的问题：\n"
        assert row["fixed_prompt_sha256"]==old.digest(row["fixed_prompt"].encode())
    return {(r["instance"],r["role"]):r for r in rows}


def instances(n,calibration=False):
    assert 1<=n<=128
    canonical,_,_,_=old.assets()
    cohort=[]
    for row in canonical[:n]:
        i=row["instance"]
        if calibration:
            question=old.TRAIN_QUESTIONS[(i-1)%len(old.TRAIN_QUESTIONS)]
            cohort.append(dict(instance=i,workflow_id=f"peer-gen-cal-{i:03}",question=question,finqa_line=None,
                               question_line_sha256=old.digest(question.encode())))
        else:
            cohort.append(dict(row,workflow_id=f"peer-gen-test-{i:03}"))
    return cohort


def prompt_for(tmpl,lane,history):
    prompt=tmpl["fixed_prompt"]+lane["question"]
    dep={"executing":("planning","规划员的实际输出"),"expressing":("executing","分析员的实际输出"),
         "reviewing":("expressing","撰稿人的实际输出")}
    if tmpl["role"] in dep:
        stage,label=dep[tmpl["role"]]
        prompt+="\n\n"+label+"：\n"+history[stage]
    return prompt+"\n\n回答："


class Frontier:
    """A single ordered graph channel updates all distinct agent IDs from the live per-instance stage."""
    def __init__(self,url,cohort,templates):
        self.url=url
        self.ids={r["instance"]:[templates[r["instance"],s]["agent_id"] for s in ROLES] for r in cohort}
        self.pos=dict.fromkeys(self.ids,0)
        self.lock=threading.Lock()
        self.calls=0
        self.http_seconds=0.

    def update(self,http,instance=None,position=0):
        with self.lock:
            if instance is not None:
                self.pos[instance]=position
            distances={agent:j-self.pos[i] if self.pos[i]<=j else len(ROLES)+1
                       for i,agents in self.ids.items() for j,agent in enumerate(agents)}
            buckets=defaultdict(list)
            for agent,d in distances.items():buckets[d].append(agent)
            start=time.perf_counter()
            reply=http.post(self.url+"/v1/update",json=dict(agent_data=distances,timestep_data=dict(buckets),timestep_cnt=self.calls),timeout=90)
            reply.raise_for_status()
            assert reply.json().get("status")=="success"
            self.http_seconds+=time.perf_counter()-start
            self.calls+=1


def frozen_rows(path,cohort,templates,tok,limit):
    raw=path.read_bytes()
    rows=[json.loads(l) for l in raw.splitlines()]
    assert len(rows)==4*len(cohort)==len({r["rid"] for r in rows})
    result={}
    for i,lane in enumerate(cohort):
        history={}; seq=rows[4*i:4*i+4]
        for j,(role,r) in enumerate(zip(ROLES,seq,strict=True)):
            t=templates[lane["instance"],role]
            p=prompt_for(t,lane,history)
            assert all(r[k]==v for k,v in lane.items())
            assert r["rid"]==lane["workflow_id"]+"-"+role and r["role"]==role and r["stage"]==j
            assert r["agent"]==r["template_id"]==t["agent_id"] and r["fixed_prompt_sha256"]==t["fixed_prompt_sha256"]
            assert r["prompt"]==p and tok.encode(p,add_special_tokens=True)==r["input_ids"]
            assert old.ids_hash(r["input_ids"])==r["prompt_sha256"]
            assert 0<len(r["output_ids"])<=limit and r["finish_reason"]["type"] in ("stop","length")
            assert r["output_text"]==tok.decode(r["output_ids"],skip_special_tokens=True)
            history[role]=r["output_text"]
        result[lane["workflow_id"]]=seq
    return result,old.digest(raw)


def serializable(rows):
    return b"".join((json.dumps({k:r[k] for k in CORE},ensure_ascii=False,separators=(",",":"))+"\n").encode() for r in rows)


def run_lanes(url,cohort,templates,tok,arm,*,frozen=None,limit=64,context=1536,transport=old.client,progress=None):
    completed=progress if progress is not None else {}
    for lane in cohort:
        completed[lane["instance"]]=[]
    seeds={}
    if frozen is None:
        for lane in cohort:
            p=prompt_for(templates[lane["instance"],ROLES[0]],lane,{})
            seeds[lane["instance"]]=(p,tok.encode(p,add_special_tokens=True))
    graph=Frontier(url,cohort,templates) if arm=="kvflow" else None
    barrier=threading.Barrier(len(cohort)+1,timeout=150)
    def worker(lane):
        i=lane["instance"];owner=lane["workflow_id"];hist={};seq=completed[i]
        with transport() as http:
            barrier.wait();release=time.perf_counter()
            for j,role in enumerate(ROLES):
                if j and graph:graph.update(http,i,j)
                template=templates[i,role]
                if frozen is not None:
                    source=frozen[owner][j];p,ids=source["prompt"],source["input_ids"]
                elif j==0:
                    p,ids=seeds[i]
                else:
                    p=prompt_for(template,lane,hist);ids=tok.encode(p,add_special_tokens=True)
                assert len(ids)+limit<=context
                rid=f"{owner}-{role}"
                body=dict(rid=rid,input_ids=ids,agent_id=template["agent_id"],
                          sampling_params=dict(temperature=0,ignore_eos=False,max_new_tokens=limit))
                if arm=="hmm":body["workflow_id"]=owner
                sent=time.perf_counter()
                res=http.post(url+"/generate",json=body,timeout=400);res.raise_for_status()
                d=res.json();stop=time.perf_counter();meta=d["meta_info"];out=d["output_ids"]
                assert meta["id"]==rid and meta["prompt_tokens"]==len(ids) and 1<=len(out)==meta["completion_tokens"]<=limit
                assert meta["finish_reason"]["type"] in ("stop","length")
                text=tok.decode(out,skip_special_tokens=True);hist[role]=text
                seq.append(dict(**lane,rid=rid,stage=j,role=role,agent=template["agent_id"],template_id=template["template_id"],
                    fixed_prompt_sha256=template["fixed_prompt_sha256"],prompt=p,input_ids=ids,prompt_sha256=old.ids_hash(ids),
                    output_text=text,output_ids=out,finish_reason=meta["finish_reason"],cached_tokens=meta["cached_tokens"],
                    release_s=release-start,sent_s=sent-start,received_s=stop-start))
            if graph:graph.update(http,i,len(ROLES))
        return seq
    with ThreadPoolExecutor(max_workers=len(cohort)) as pool,transport() as http:
        futures=[pool.submit(worker,lane) for lane in cohort]
        start=time.perf_counter()
        try:
            if graph:graph.update(http)
            barrier.wait()
        except BaseException:
            barrier.abort();raise
        sequences=[f.result() for f in futures]
    rows=[r for seq in sequences for r in seq]
    assert len(rows)==4*len(cohort)==len({r["rid"] for r in rows})
    events=sorted((r[key],d) for r in rows for key,d in (("sent_s",1),("received_s",-1)))
    peak=current=0
    for _,delta in events:
        current+=delta;peak=max(current,peak)
    assert current==0
    times={seq[-1]["workflow_id"]:seq[-1]["received_s"] for seq in sequences}
    result=dict(mode="frozen-input-closed-loop" if frozen is not None else "natural-closed-loop",arm=arm,
                workflows=len(cohort),requests=len(rows),concurrent_inflight_http_peak=peak,
                group_makespan_s=max(times.values()),mean_workflow_s=mean(times.values()),median_workflow_s=median(times.values()),
                workflow_completion_from_release_barrier_s=times,input_tokens=sum(len(r["input_ids"]) for r in rows),
                output_tokens=sum(len(r["output_ids"]) for r in rows),cached_tokens=sum(r["cached_tokens"] for r in rows),
                graph_updates=graph.calls if graph else 0,graph_http_s=graph.http_seconds if graph else 0)
    return rows,result
