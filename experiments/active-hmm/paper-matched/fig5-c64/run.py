"""Full 64-lane Fig.5 runs. CPU-only without --run. Every measured workflow has ten real stages."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import importlib.util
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

HERE=Path(__file__).resolve().parent
FIG=HERE.parent/'fig5'
ROOT=FIG.parents[3]
spec=importlib.util.spec_from_file_location('published_local_fig5',FIG/'run.py')
fig=importlib.util.module_from_spec(spec)
spec.loader.exec_module(fig)
ARMS={'gpu':'01-gpu','kvflow':'02-kvflow','hmm':'03-hmm'}
PREFILLS=re.compile(r'Prefill batch\. #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)')
DECODES=re.compile(r'Decode batch\. #running-req: (\d+).*?cuda graph: (True|False)')


def read(path):
    return json.loads(path.read_text())


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def schedule(flows,ri):
    prefix='calibration' if ri==0 else 'heldout'
    result={}
    for lane,flow in enumerate(flows):
        assert flow['workflow']==lane
        owner=f'fig5-{prefix}-w{lane}-r{ri}'
        for stage,step in enumerate(flow['runs'][ri]):
            role=step['agent'];tokens=flow['agents'][role]+step['suffix'];rid=f'{owner}-s{stage}'
            result[rid]=(owner,lane,stage,role,fig.digest(tokens))
    assert len(result)==640
    return result


def input_contract():
    flows=fig.load()
    assert len(flows)==64
    fixed=[(role,seq) for f in flows for role,seq in f['agents'].items()]
    assert len(fixed)==len(set(role for role,_ in fixed))==640
    assert all(len(tokens)==1024 for _,tokens in fixed)
    sorted_ids=sorted(seq for _,seq in fixed)
    max_lcp=max(next((i for i,(l,r) in enumerate(zip(x,y)) if l!=r),len(x))
                for x,y in zip(sorted_ids,sorted_ids[1:]))
    cal=schedule(flows,0);held=schedule(flows,1)
    overlap={r[-1] for r in cal.values()} & {r[-1] for r in held.values()}
    assert not overlap and not set(cal).intersection(held)
    assert len({r[-1] for r in held.values()})==640
    return flows,dict(source=fig.SHA,global_agents=640,lanes=64,stages_per_lane=10,real_requests_per_round=640,
                      max_common_static_prefix_tokens=max_lcp,distinct_first_tokens=len({seq[0] for _,seq in fixed}),
                      train_round=0,heldout_round=1,train_test_shared_full_prompts=0,
                      train_input_sha=fig.digest(list(cal.items())),heldout_input_sha=fig.digest(list(held.items())),
                      calibration_generation_tokens=1,role_training_only_from='640 HTTP completions of GPU-only unscored round 0; freeze before measured round 1',
                      warmup='two standalone fixed-prefix requests per role, in GPU-only calibration issue order; same order all arms, no workflow identity',
                      fixed_gpu_slots=32768,host_decimal_gb=96,admission_cap=16,physical_cuda_graph_batch=16,
                      worst_case_device_reserve_slots=32768-16*1536,host_slots_estimate=int(96e9//131072),
                      static_tokens_across_roles=640*1024,static_bytes_bf16=640*1024*131072,
                      chunked_prefill_size=256,decode='greedy, ignore EOS, exactly 256 generated tokens per full request',
                      offered_load='64 independent lanes released together once, each posts the next stage only after its own reply',
                      source_provenance='local fixed reconstruction, not the original unpublished random stream')


def fit_model(log_path,model_path):
    # No test file/flow graph is available to this function.
    sys.path.insert(0,str(ROOT/'runtime/kvflow-hmm-confirmed/python/sglang/srt'))
    from hmm_shadow.agent_policy import AgentDistanceHMM
    observations=records(log_path); by=defaultdict(list)
    assert len(observations)==640 and len({r['rid'] for r in observations})==640
    for r in observations:
        assert r['round_id']==0 and '-calibration-' in r['owner']
        by[r['owner']].append(r)
    assert len(by)==64
    seqs=[]
    for owner in sorted(by):
        seq=by[owner]
        assert [r['stage'] for r in seq]==list(range(10))
        seqs.append([r['agent'] for r in seq])
    assert len({role for seq in seqs for role in seq})==640
    model=AgentDistanceHMM.fit(seqs,clones=2,iterations=20)
    model.save(model_path,metadata=dict(actual_calibration_http_sha256=sha(log_path),instances=64,observations=640,
               clones=2,iterations=20,measured_data_used=False,calibration_rids=sorted(r['rid'] for r in observations)))
    return sha(model_path)


def template_warmup(url,flows,path,role_order):
    templates={role:tokens for flow in flows for role,tokens in flow['agents'].items()}
    assert len(role_order)==640 and set(role_order)==set(templates)
    start=time.perf_counter()
    with fig.client() as http,(path/'warmup.jsonl').open('x') as log:
        for role in role_order:
            for repeat in range(2):
                row=fig.generate(http,url,templates[role],role,1,f'warm-{repeat}-{role}')
                log.write(json.dumps(row)+'\n')
    return time.perf_counter()-start


def replay(url,arm,flows,ri,out):
    # Independent lanes share a one-time release; no barrier between stages.
    prefix='calibration' if ri==0 else 'heldout'
    generation_limit=1 if ri==0 else 256
    start_gate=threading.Event();cancel=threading.Event();lock=threading.Lock()
    ready=threading.Barrier(65,timeout=120)
    graph=fig.CurrentGraph(url,flows,active=arm=='kvflow')
    now=time.perf_counter
    rows=[];clocks=[];begin=0.
    with (out/f'{prefix}-{ri}-requests.jsonl').open('x',buffering=1) as log:
        def lane(i):
            owner=f'fig5-{prefix}-w{i}-r{ri}'
            with fig.client() as http:
                ready.wait();start_gate.wait()
                if cancel.is_set():return
                release=now()-begin
                flow=flows[i]
                for j,step in enumerate(flow['runs'][ri]):
                    if cancel.is_set():return
                    if j:graph.update(http,i,j)
                    role=step['agent'];tokens=flow['agents'][role]+step['suffix'];issued=now()-begin
                    row=fig.generate(http,url,tokens,role,generation_limit,f'{owner}-s{j}',owner)
                    end=now()-begin
                    assert row['finish_reason']['type']=='length'
                    row.update(workflow=i,round_id=ri,stage=j,owner=owner,start_s=issued,end_s=end)
                    with lock:rows.append(row);log.write(json.dumps(row)+'\n')
                # Record arrival of last generate reply independent of terminal graph update.
                clocks.append(dict(workflow=i,release_s=release,last_reply_s=end))
                graph.update(http,i,10)
        with ThreadPoolExecutor(64) as pool,fig.client() as http:
            tasks=[pool.submit(lane,i) for i in range(64)]
            try:
                ready.wait();begin=now();graph.update(http,0,0);start_gate.set()
                for task in tasks:task.result()
            finally:
                cancel.set();start_gate.set()
    elapsed=now()-begin
    assert len(rows)==640 and len(clocks)==64
    actual,evidence=0,[]
    for t,delta in sorted([(r['start_s'],1) for r in rows]+[(r['end_s'],-1) for r in rows]):
        actual+=delta;evidence.append((t,actual))
    assert max(n for _,n in evidence)==64
    expected=schedule(flows,ri)
    for row in rows:
        assert expected[row['rid']]==(row['owner'],row['workflow'],row['stage'],row['agent'],row['prompt_sha256'])
    report=dict(arm=arm,round=ri,requests=len(rows),generated=sum(len(r['output_ids']) for r in rows),
                cached_tokens=sum(r['cached_tokens'] for r in rows),peak_client_inflight=max(n for _,n in evidence),
                inclusive_group_s=elapsed,last_completion_s=max(v['last_reply_s'] for v in clocks),
                mean_workflow_s=statistics.mean(v['last_reply_s'] for v in clocks),
                median_workflow_s=statistics.median(v['last_reply_s'] for v in clocks),
                workflow_p95_s=sorted(v['last_reply_s'] for v in clocks)[math.ceil(.95*len(clocks))-1],
                graph_updates=graph.tick,graph_http_s=sum(graph.times),workflows=sorted(clocks,key=lambda v:v['workflow']))
    assert report['generated']==640*generation_limit
    assert report['graph_updates']==(641 if arm=='kvflow' else 0)
    return report


def command(arm,model,admission=16,host_gb=96,source=None):
    assert admission in (8,16)
    old=read(FIG/ARMS[arm]/'launch.json')
    tree,revision=(Path(old['source_tree']),old['source_commit']) if source is None else source
    cmd=old['command'].copy()
    assert not subprocess.check_output(['git','-C',tree,'status','--porcelain'])
    assert subprocess.check_output(['git','-C',tree,'rev-parse','HEAD'],text=True).strip()==revision
    assert cmd.count('--disable-cuda-graph')==1
    cmd.remove('--disable-cuda-graph')
    cmd[cmd.index('--chunked-prefill-size')+1]='256'
    for flag,value in [('--max-total-tokens','32768'),('--max-running-requests',str(admission))]:
        cmd[cmd.index(flag)+1]=value
    if arm!='gpu':cmd[cmd.index('--hicache-size')+1]=str(host_gb)
    cmd+=['--cuda-graph-bs',str(admission),'--cuda-graph-max-bs',str(admission)]
    if arm=='hmm':cmd[cmd.index('--hmm-cache-model')+1]=str(model)
    return tree,cmd


@contextmanager
def service(arm,path,device,model,admission=16,host_gb=96,source=None):
    tree,cmd=command(arm,model,admission,host_gb,source)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    cmd[cmd.index('--port')+1]=str(port)
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),PYTHONPATH=f'{tree}/python:{tree}:'+os.environ.get('PYTHONPATH',''))
    url=f'http://127.0.0.1:{port}'
    with (path/'server.log').open('w') as log,fig.client() as ctl:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            start=time.monotonic()
            while time.monotonic()-start<300:
                if proc.poll() is not None:raise RuntimeError(f'server exited: {path}')
                try:
                    res=ctl.get(url+'/get_server_info',timeout=3)
                    if res.ok:break
                except fig.requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError(path)
            cfg=res.json()
            assert cfg['max_total_tokens']==32768 and cfg['max_running_requests']==admission and cfg['cuda_graph_bs']==[admission]
            assert cfg['context_length']==2048 and cfg['chunked_prefill_size']==256 and not cfg['disable_cuda_graph_padding']
            assert cfg['enable_hierarchical_cache']==(arm!='gpu')
            if arm!='gpu':assert cfg['hicache_size']==host_gb and cfg['enable_holding']
            assert bool(cfg.get('hmm_cache_model'))==(arm=='hmm')
            assert cfg['disable_overlap_schedule'] is False and not cfg.get('verified_repeat_tokens',0)
            if arm=='hmm':
                assert cfg['hmm_cache_prefix_lookahead'] and not cfg.get('hmm_cache_host_lookahead',False)
            fig.record_policy_launch(path,proc.pid,tree);fig.write_json(path/'server-config.json',cfg)
            yield url
            fig.write_json(path/'server-final.json',ctl.get(url+'/get_server_info',timeout=30).json())
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL);proc.wait()


def measure(arm,out,device,flows,admission=16,frozen_source=None,host_gb=96,replay_calibration=True,source=None):
    if not replay_calibration and frozen_source is None:
        raise ValueError('Separate-process calibration requires a frozen role model and the original training log')
    model=out/'model.json';path=out/arm
    path.mkdir()
    if arm!='gpu' or frozen_source is not None:
        locked=read(out/'frozen-model.json')
        training_root=out if frozen_source is None else frozen_source
        assert sha(model)==locked['model_sha256'] and sha(training_root/'gpu/calibration-0-requests.jsonl')==locked['training_sha256']
    with service(arm,path,device,model,admission,host_gb,source) as url:
        if replay_calibration:
            calibration=replay(url,arm,flows,0,path)
            fig.write_json(path/'calibration.json',calibration)
        if arm=='gpu' and frozen_source is None:
            assert not (path/'heldout-1-requests.jsonl').exists()
            t=time.monotonic();trainlog=path/'calibration-0-requests.jsonl'
            fingerprint=fit_model(trainlog,model)
            settle=time.monotonic()-t
            order=[r['agent'] for r in sorted(records(trainlog),key=lambda r:r['start_s'])]
            locked=dict(model_sha256=fingerprint,training_sha256=sha(trainlog),warmup_role_order=order,
                        training_artifact=str(trainlog),common_postcalibration_interval_s=settle)
            fig.write_json(out/'frozen-model.json',locked)
        elif replay_calibration:
            time.sleep(locked['common_postcalibration_interval_s'])
        warm=template_warmup(url,flows,path,locked['warmup_role_order'])
        with (path/'server.log').open('rb') as serverlog:
            serverlog.seek(0,2)
            result=replay(url,arm,flows,1,path)
            measured_log=serverlog.read().decode(errors='replace')
        pf=[tuple(map(int,x)) for x in PREFILLS.findall(measured_log)]
        dc=Counter((int(n),mode) for n,mode in DECODES.findall(measured_log))
        result.update(warmup_s=warm,decode_periodic_samples={str(k):v for k,v in dc.items()},
                      scheduler_peak_sampled_real_decode=max((n for n,_ in dc),default=0),
                      scheduler_peak_queue=max((int(v) for v in re.findall(r'#queue-req: (\d+)',measured_log)),default=0),
                      prefill_shapes={str(k):v for k,v in Counter(pf).items()},frozen_model_sha256=sha(model))
        assert result['scheduler_peak_sampled_real_decode']>1 and all(m=='True' for _,m in dc)
        assert len(pf)>=1 and result['peak_client_inflight']==64
    desc=(path/'server.log').read_text(errors='replace')
    assert f'Capture cuda graph bs [{admission}]' in desc
    result['actual_pool_slots']=re.findall(r'device size: (\d+), host size: (\d+)',desc)
    if arm!='gpu':assert ['32768',str(host_gb*10**9//131072)] in [list(pair) for pair in result['actual_pool_slots']]
    fig.write_json(path/'summary.json',result)
    print(arm,result['inclusive_group_s'],result['last_completion_s'],result['scheduler_peak_sampled_real_decode'],flush=True)


def comparison(out):
    summary={k:read(out/k/'summary.json') for k in ARMS}
    samples={k:{r['rid']:r for r in records(out/k/'heldout-1-requests.jsonl')} for k in ARMS}
    from itertools import combinations
    matched={}
    for l,r in combinations(ARMS,2):
        assert samples[l].keys()==samples[r].keys()
        changed=[];hits=0
        for rid,x in samples[l].items():
            y=samples[r][rid]
            assert all(x[k]==y[k] for k in ('rid','workflow','stage','agent','owner','prompt_sha256','finish_reason','input_tokens'))
            pairs=list(zip(x['output_ids'],y['output_ids'],strict=True))
            assert len(pairs)==256
            hits+=sum(a==b for a,b in pairs)
            if x['output_ids']!=y['output_ids']:
                changed.append(dict(rid=rid,first_different_token=next(i for i,(a,b) in enumerate(pairs,1) if a!=b)))
        matched[f'{l}/{r}']=dict(exact_requests=640-len(changed),changed=changed,identical_token_positions=hits,
            full_token_positions=163840,elapsed_ratio=summary[l]['inclusive_group_s']/summary[r]['inclusive_group_s'])
    fig.write_json(out/'comparison.json',dict(modes=summary,paired=matched,normalized_gpu_only_makespan={
        k:summary['gpu']['inclusive_group_s']/m['inclusive_group_s'] for k,m in summary.items()}))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',action='store_true',help='start the three real GPU services')
    p.add_argument('--device',type=int,default=0);p.add_argument('--out',type=Path,default=HERE/'measured')
    opts=p.parse_args();flows,info=input_contract()
    if opts.run:
        opts.out.mkdir(parents=True,exist_ok=False)
        fig.write_json(opts.out/'design.json',dict(**info,device=opts.device,arm_order=list(ARMS)))
        for a in ARMS:measure(a,opts.out,opts.device,flows)
        comparison(opts.out)
    else:
        for a in ARMS:command(a,Path('role-model-after-calibration.json'))
        fig.write_json(HERE/'cpu-source-check.json',info)
        print(json.dumps(info,indent=2))
