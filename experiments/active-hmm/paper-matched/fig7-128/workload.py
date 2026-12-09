"""Immutable FinQA 100+28 cohort and four real PEER role turns."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean,median

import yaml
from transformers import AutoTokenizer

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
DATA=ROOT/"datasets/peer"
MODEL=ROOT/"models/Meta-Llama-3.1-8B"
FIG=HERE.parent/"fig7"
sys.path.insert(0,str(FIG))
from replay import GraphFrontier,ROLES,client

spec=importlib.util.spec_from_file_location("peer_renderer",HERE.parents[1]/"peer/run.py")
renderer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(renderer)
LIMIT=64
TOKENS=32768
CONTEXT=1536
HOST=6
TRAIN_QUESTIONS=[
 "How should a fictional cooperative separate prepaid forklift maintenance from monthly expenses?",
 "A classroom print shop sells notebooks on credit. How can it forecast weekly cash collections?",
 "How might a coastal seed library measure its replacement reserves without confusing them with revenue?",
 "Compare subscription and one-time sales for a hypothetical neighborhood bicycle map publisher.",
 "Which monthly cash movements should a volunteer-run observatory track before replacing a lens?",
 "How can a fictional tea pavilion distinguish an inventory write-off from a change in selling price?",
 "What evidence would help a student ceramics studio evaluate a small kiln rental offer?",
 "How might a community tool shed assess the risk that its only storage lease will expire?"]
CORE=("rid","workflow_id","instance","finqa_line","question_line_sha256","stage","agent","question",
      "prompt","input_ids","prompt_sha256","output_text","output_ids","finish_reason")
def digest(data): return hashlib.sha256(data).hexdigest()
def ids_hash(ids): return digest(json.dumps(ids).encode())
def dump(path,data): path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+"\n")
def immutable(path,data):
    if path.exists():
        if path.read_bytes()!=data: raise ValueError(f"Conflicting existing capture: {path}")
    else:
        with path.open("xb") as f: f.write(data)
def assets():
    manifests={a['path']:a['sha256'] for a in json.loads((DATA/'manifest.json').read_text())['files']}
    templates={}
    sources={}
    for name in ['v20240704/FinQA.jsonl',*(f'templates/{r}.yaml' for r in ROLES)]:
        raw=(DATA/name).read_bytes(); sources[name]=digest(raw)
        assert sources[name]==manifests[name]
        if name.startswith('templates/'):
            t=yaml.safe_load(raw)
            templates[Path(name).stem]='\n\n'.join(t[k].rstrip() for k in ('introduction','target','instruction'))
    lines=(DATA/'v20240704/FinQA.jsonl').read_bytes().splitlines(keepends=True)
    questions=[json.loads(l)['text'] for l in lines]
    assert len(set(questions))==len(lines)==100 and set(questions).isdisjoint(TRAIN_QUESTIONS)
    cohort=[]
    for i,n in enumerate([*range(1,101),*range(1,29)],1):
        cohort.append(dict(instance=i,workflow_id=f'peer128-{i:03}',finqa_line=n,
                           question_line_sha256=digest(lines[n-1]),question=questions[n-1]))
    train=[dict(instance=i,workflow_id=f'peer-independent-cal-{i:02}',finqa_line=None,
                question_line_sha256=digest(q.encode()),question=q) for i,q in enumerate(TRAIN_QUESTIONS,1)]
    return cohort, train, templates, sources

def tokenizer(): return AutoTokenizer.from_pretrained(MODEL,local_files_only=True)
def capture_line(row):
    return (json.dumps({k:row[k] for k in CORE},ensure_ascii=False,separators=(',',':'))+'\n').encode()
def read_frozen(path,cohort,templates,tok):
    raw=path.read_bytes()
    rows=[json.loads(line) for line in raw.splitlines()]
    assert len(rows)==len(cohort)*4 and len({r['rid'] for r in rows})==len(rows)
    result={}
    for i,lane in enumerate(cohort):
        hist={};seq=[]
        for j,role in enumerate(ROLES):
            row=rows[i*4+j]
            assert all(row[k]==v for k,v in lane.items()) and row['rid']==f"{lane['workflow_id']}-{role}"
            assert row['stage']==j and row['agent']==role
            p=renderer.render(templates[role],role,lane['question'],hist)
            assert row['prompt']==p and row['input_ids']==tok.encode(p,add_special_tokens=True)
            assert row['prompt_sha256']==ids_hash(row['input_ids'])
            assert 0<len(row['output_ids'])<=LIMIT and row['finish_reason']['type'] in ('stop','length')
            assert row['output_text']==tok.decode(row['output_ids'],skip_special_tokens=True)
            hist[role]=row['output_text'];seq.append(row)
        result[lane['workflow_id']]=seq
    return result,digest(raw)

def run_lanes(url,cohort,templates,tok,arm,frozen=None,transport=client):
    """The timer includes the initial graph update and waits for the last real model response."""
    owners=[w['workflow_id'] for w in cohort]
    frontier=GraphFrontier(url,owners) if arm=='kvflow' else None
    clock=time.perf_counter
    first={}
    if frozen is None:
        for lane in cohort:
            p=renderer.render(templates['planning'],'planning',lane['question'],{})
            first[lane['workflow_id']]=(p,tok.encode(p,add_special_tokens=True))
    barrier=threading.Barrier(len(cohort)+1,timeout=120)
    def lane_work(lane):
        owner=lane['workflow_id'];hist={};seq=[]
        with transport() as http:
            barrier.wait()
            release=clock()
            for j,role in enumerate(ROLES):
                if j and frontier: frontier.update(http,owner,j)
                if frozen is not None:
                    src=frozen[owner][j]
                    p,ids=src['prompt'],src['input_ids']
                elif j:
                    p=renderer.render(templates[role],role,lane['question'],hist)
                    ids=tok.encode(p,add_special_tokens=True)
                else:
                    p,ids=first[owner]
                assert len(ids)+LIMIT<=CONTEXT
                rid=f'{owner}-{role}'
                body=dict(rid=rid,input_ids=ids,agent_id=role,
                          sampling_params=dict(temperature=0,max_new_tokens=LIMIT,ignore_eos=False))
                if arm=='hmm':body['workflow_id']=owner
                sent=clock()
                reply=http.post(url+'/generate',json=body,timeout=300)
                reply.raise_for_status();response=reply.json();received=clock()
                meta=response['meta_info']; output=response['output_ids']
                assert meta['id']==rid and meta['prompt_tokens']==len(ids)
                assert 1<=len(output)==meta['completion_tokens']<=LIMIT and meta['finish_reason']['type'] in ('stop','length')
                text=tok.decode(output,skip_special_tokens=True)
                hist[role]=text
                seq.append(dict(**lane,rid=rid,stage=j,agent=role,prompt=p,input_ids=ids,prompt_sha256=ids_hash(ids),
                    output_text=text,output_ids=output,finish_reason=meta['finish_reason'],cached_tokens=meta['cached_tokens'],
                    sent_s=sent-begin,received_s=received-begin,release_s=release-begin))
            if frontier:frontier.update(http,owner,len(ROLES))
        return seq
    with ThreadPoolExecutor(max_workers=len(cohort)) as pool,transport() as http:
        futures=[pool.submit(lane_work,lane) for lane in cohort]
        begin=clock()
        try:
            if frontier:frontier.update(http)
            barrier.wait()
        except BaseException:
            barrier.abort();raise
        records=[f.result() for f in futures]
    rows=[r for lane in records for r in lane]
    events=sorted((r[k],d) for r in rows for k,d in [('sent_s',1),('received_s',-1)])
    peak=cur=0
    for _,d in events: cur+=d;peak=max(cur,peak)
    assert not cur and len(rows)==len({r['rid'] for r in rows})==4*len(cohort)
    times={seq[0]['workflow_id']:seq[-1]['received_s'] for seq in records}
    summary=dict(arm=arm,workflows=len(cohort),concurrent_inflight_http_peak=peak,requests=len(rows),
        mode='closed-loop-frozen-inputs' if frozen is not None else 'natural-four-role-render',
        group_makespan_s=max(times.values()),mean_workflow_s=mean(times.values()),median_workflow_s=median(times.values()),
        workflow_completion_from_release_barrier_s=times,output_tokens=sum(len(r['output_ids']) for r in rows),
        input_tokens=sum(len(r['input_ids']) for r in rows),cached_tokens=sum(r['cached_tokens'] for r in rows),
        graph_updates=frontier.calls if frontier else 0,graph_http_s=frontier.http_seconds if frontier else 0)
    return rows,summary
