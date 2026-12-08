"""Run the frozen 16-question, four-stage PEER benchmark on an allocated GPU."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time

import requests

from replay import HERE, client, load, run_group
ROOT=HERE.parents[3]
sys.path.insert(0,str(ROOT/'scripts'))
from run_active_hmm import record_policy_launch

def write(path,data):
    path.write_text(json.dumps(data,indent=2,ensure_ascii=False)+'\n')

@contextmanager
def service(args,arm,out,manifest):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port=sock.getsockname()[1]
    source=args.candidate if arm=='hmm' else args.baseline
    if subprocess.check_output(['git','-C',str(source),'status','--porcelain']).strip():
        raise ValueError(f'Use a clean pinned source checkout: {source}')
    cmd=[str(ROOT/'scripts/serve.sh'),'Meta-Llama-3.1-8B','kvflow' if arm in ('hmm','kvflow') else arm,
         '--max-running-requests','16']
    if arm=='hmm':
        model=HERE.parents[1]/'peer/peer-agent.json'
        assert hashlib.sha256(model.read_bytes()).hexdigest()==manifest['role_model_sha256']
        cmd+=['--hmm-cache-model',str(model),'--hmm-cache-prefix-lookahead','--hmm-cache-host-lookahead']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=args.device,KVFLOW_PORT=str(port),KVFLOW_CONTEXT='1536',
             KVFLOW_TOKENS='12288',KVFLOW_HOST_GIB='2',KVFLOW_LOG_LEVEL='info',
             PYTHONPATH=f'{source}/python:{source}:'+os.environ.get('PYTHONPATH',''))
    url=f'http://127.0.0.1:{port}'
    with (out/'server.log').open('x') as log, client() as http:
        proc=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=log,start_new_session=True)
        try:
            deadline=time.monotonic()+300
            while time.monotonic()<deadline:
                if proc.poll() is not None: raise RuntimeError(f'Server exited {proc.returncode}. See {log.name}')
                try:
                    r=http.get(url+'/get_server_info',timeout=3)
                    if r.ok: break
                except requests.ConnectionError:
                    pass
                time.sleep(.5)
            else: raise TimeoutError(url)
            record_policy_launch(out,proc.pid,source)
            cfg=r.json()
            write(out/'server-config.json',cfg)
            assert cfg['max_running_requests']==16 and cfg['max_total_tokens']==12288 and cfg['context_length']==1536
            assert bool(cfg['enable_hierarchical_cache'])==(arm!='gpu')
            if arm!='gpu':
                assert cfg['hicache_size']==2 and cfg['hicache_write_policy']=='write_through'
            if arm=='hmm':
                assert cfg['hmm_cache_prefix_lookahead'] and cfg['hmm_cache_host_lookahead']
            if arm in ('kvflow','hmm'):
                assert cfg['enable_holding'] and not cfg['disable_prefetch']
            warm=http.post(url+'/generate',json=dict(input_ids=[31997,31999],agent_id='warmup',
                                sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=60)
            warm.raise_for_status()
            assert warm.json()['meta_info']['completion_tokens']==1
            yield url
            after=http.get(url+'/get_server_info',timeout=60)
            after.raise_for_status()
            write(out/'internal-after.json',after.json()['internal_states'])
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            except ProcessLookupError:
                pass

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',required=True)
    p.add_argument('--order',nargs='+',default=['gpu','kvflow','hmm','hicache'],choices=['gpu','hicache','kvflow','hmm'])
    p.add_argument('--start',type=int,default=1)
    p.add_argument('--baseline',type=Path,default=ROOT/'runtime/kvflow-ab-baseline')
    p.add_argument('--candidate',type=Path,default=ROOT/'runtime/kvflow-hmm-confirmed')
    p.add_argument('--out',type=Path,default=HERE/'runs-8b')
    args=p.parse_args()
    manifest,_=load()
    for n,arm in enumerate(args.order,args.start):
        out=args.out/f'{n:02}-{arm}'
        out.mkdir(parents=True,exist_ok=False)
        write(out/'spec.json',dict(arm=arm,model='Meta-Llama-3.1-8B',device=args.device,trace=manifest['measured_16_sha256'],
              data_workflows=16,stages=4,real_requests=64,max_new_tokens=64,stop_at_eos=True,
              given_graph=arm=='kvflow',hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
              for p in (HERE/'run.py',HERE/'replay.py',HERE/'manifest.json')}))
        with service(args,arm,out,manifest) as url:
            summary,rows=run_group(url,arm)
            (out/'requests.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        log=(out/'server.log').read_text(errors='replace')
        if any(k in log for k in ('Traceback (most recent call last)','Prefill out of memory','[Prefetch] Exception')):
            raise RuntimeError(f'Backend error in {out}/server.log')
        summary['logged_max_prefill_batch']=max([0,*map(int,re.findall(r'Prefill batch\. #new-seq: (\d+)',log))])
        summary['logged_max_decode_batch']=max([0,*map(int,re.findall(r'Decode batch\. #running-req: (\d+)',log))])
        write(out/'summary.json',summary)
        if summary['peak_client_inflight'] != 16:
            raise RuntimeError(f"Expected 16 overlapping real HTTP requests, measured {summary['peak_client_inflight']}")
        print(arm,summary['group_makespan_s'],summary['peak_client_inflight'],summary['outputs_equal_archived'],flush=True)

if __name__=='__main__':
    main()
