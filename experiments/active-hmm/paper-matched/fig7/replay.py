"""Release sixteen real, distinct work items together; each advances after its own reply."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import statistics
import threading
import time

import requests

HERE=Path(__file__).resolve().parent
ROLES=('planning','executing','expressing','reviewing')
CLOCK=time.perf_counter

def load():
    manifest=json.loads((HERE/'manifest.json').read_text())
    raw=(HERE/'measured-16.jsonl').read_bytes()
    if hashlib.sha256(raw).hexdigest()!=manifest['measured_16_sha256']:
        raise ValueError('Measured trace SHA-256 differs from the frozen manifest')
    groups=defaultdict(list)
    for line in raw.splitlines():
        row=json.loads(line)
        assert hashlib.sha256(json.dumps(row['input_ids']).encode()).hexdigest()==row['prompt_sha256']
        groups[row['workflow_id']].append(row)
    assert len(groups)==16
    for rows in groups.values():
        assert [r['agent'] for r in rows]==list(ROLES) and [r['stage'] for r in rows]==list(range(4))
    return manifest,groups

def client():
    http=requests.Session()
    http.trust_env=False
    return http

class GraphFrontier:
    """Minimum reachable distance over currently active lanes sharing four role IDs."""
    def __init__(self,url,groups):
        self.url=url
        self.positions=dict.fromkeys(groups,0)
        self.lock=threading.Lock()
        self.published=None
        self.calls=0
        self.http_seconds=0.

    def update(self,http,owner=None,position=0):
        with self.lock:
            if owner is not None:
                if position==len(ROLES):
                    del self.positions[owner]
                else:
                    self.positions[owner]=position
            if not self.positions:
                return
            ds={role:min((index-p if p<=index else len(ROLES)) for p in self.positions.values())
                for index,role in enumerate(ROLES)}
            if ds==self.published:
                return
            groups=defaultdict(list)
            for role,d in ds.items():
                groups[d].append(role)
            start=CLOCK()
            reply=http.post(self.url+'/v1/update',json=dict(agent_data=ds,timestep_data=groups,
                                              timestep_cnt=self.calls),timeout=60)
            reply.raise_for_status()
            assert reply.json().get('status')=='success'
            self.http_seconds+=CLOCK()-start
            self.published=ds
            self.calls+=1

def run_group(url,arm):
    manifest,groups=load()
    frontier=GraphFrontier(url,groups) if arm=='kvflow' else None
    barrier=threading.Barrier(len(groups)+1,timeout=90)
    def worker(owner):
        rows=[]
        with client() as http:
            barrier.wait()
            released=CLOCK()
            for index,source in enumerate(groups[owner]):
                if index and frontier:
                    frontier.update(http,owner,index)
                payload=dict(rid=source['rid'],agent_id=source['agent'],input_ids=source['input_ids'],
                             sampling_params=manifest['decoding'])
                if arm=='hmm':
                    payload['workflow_id']=owner
                sent=CLOCK()
                response=http.post(url+'/generate',json=payload,timeout=240)
                response.raise_for_status()
                data=response.json()
                received=CLOCK()
                ids=data['output_ids']
                meta=data['meta_info']
                assert meta['id']==source['rid'] and meta['prompt_tokens']==len(source['input_ids'])
                assert meta['completion_tokens']==len(ids) and 0<len(ids)<=64 and meta['finish_reason']
                rows.append(dict(rid=source['rid'],workflow_id=owner,stage=index,finqa_line=source['finqa_line'],
                            prompt_sha256=source['prompt_sha256'],agent=source['agent'],output_ids=ids,
                            finish_reason=meta['finish_reason'],cached_tokens=meta['cached_tokens'],
                            sent_s=sent-begin,received_s=received-begin,
                            matches_archived_output=ids==source['output_ids'] and meta['finish_reason']==source['finish_reason']))
            end=received
            if frontier:
                frontier.update(http,owner,len(ROLES))
        return rows,dict(workflow_id=owner,finqa_line=rows[0]['finqa_line'],completion_from_group_start_s=end-begin,
                  end_to_end_from_lane_release_s=end-released,release_offset_s=released-begin)

    with ThreadPoolExecutor(max_workers=16) as pool, client() as ctl:
        futures=[pool.submit(worker,wid) for wid in groups]
        begin=CLOCK()
        try:
            if frontier:
                frontier.update(ctl)
            barrier.wait()
        except BaseException:
            barrier.abort()
            raise
        spans=[w.result() for w in futures]
    rows=[r for lane,_ in spans for r in lane]
    lanes=[l for _,l in spans]
    assert len(rows)==len({r['rid'] for r in rows})==64
    events=sorted([(r['sent_s'],1) for r in rows]+[(r['received_s'],-1) for r in rows])
    peak=live=0
    for _,change in events:
        live+=change
        peak=max(peak,live)
    assert live==0
    # Completion is the last real reply, excluding file writes and client teardown.
    result=dict(arm=arm,trace_sha256=manifest['measured_16_sha256'],workflows=16,requests=64,
                group_makespan_s=max(l['completion_from_group_start_s'] for l in lanes),
                mean_workflow_completion_s=statistics.mean(l['completion_from_group_start_s'] for l in lanes),
                median_workflow_completion_s=statistics.median(l['completion_from_group_start_s'] for l in lanes),
                peak_client_inflight=peak,graph_calls=frontier.calls if frontier else 0,
                graph_http_s=frontier.http_seconds if frontier else 0,
                sum_generated_tokens=sum(len(r['output_ids']) for r in rows),
                cached_tokens=sum(r['cached_tokens'] for r in rows),
                outputs_equal_archived=sum(r['matches_archived_output'] for r in rows),workflow_latencies=lanes)
    return result,rows
