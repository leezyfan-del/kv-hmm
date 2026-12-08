"""Run the 128-lane PEER natural capture and fresh, frozen-input policy arms."""
import argparse
from contextlib import contextmanager
import os
import re
import signal
import socket
import subprocess
import time

from workload import *
sys.path.insert(0,str(ROOT/"scripts"))
from run_active_hmm import record_policy_launch

BASE=ROOT/"runtime/kvflow-ab-baseline"
HMM=ROOT/"runtime/kvflow-hmm-confirmed"
REVS={BASE:"1224da8efbd4c75ee84d20815ac171ccb25939d8",HMM:"22ab2619dff97589c10282a71de6da623f4a8785"}

@contextmanager
def service(device,arm,out,model,*,source=None,source_revision=None,extra_flags=()):
    tree=source if source is not None else HMM if arm=='hmm' else BASE
    expected=REVS[tree] if source is None else source_revision
    rev=subprocess.check_output(['git','-C',str(tree),'rev-parse','HEAD'],text=True).strip()
    assert rev==expected and not subprocess.check_output(['git','-C',str(tree),'status','--porcelain']).strip()
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(device),KVFLOW_PORT=str(port),KVFLOW_CONTEXT=str(CONTEXT),
             KVFLOW_TOKENS=str(TOKENS),KVFLOW_HOST_GIB=str(HOST),KVFLOW_LOG_LEVEL="info",PYTHONPATH=f"{tree}/python:{tree}",
             TOKENIZERS_PARALLELISM='false')
    cmd=[str(ROOT/'scripts/serve.sh'),'Meta-Llama-3.1-8B','gpu' if arm=='gpu' else 'kvflow',
         '--max-running-requests','128','--decode-log-interval','1']
    if arm=='hmm':cmd+=['--hmm-cache-model',str(model),'--hmm-cache-prefix-lookahead','--hmm-cache-host-lookahead']
    cmd.extend(extra_flags)
    dump(out/'launch-spec.json',dict(tree=str(tree),revision=rev,cmd=cmd,device=device,
         gpu_token_budget=TOKENS,host_decimal_gb=HOST if arm!='gpu' else 0))
    url=f'http://127.0.0.1:{port}'
    with (out/'server.log').open('x') as log,client() as http:
        proc=subprocess.Popen(cmd,env=env,cwd=ROOT,stdout=log,stderr=log,start_new_session=True)
        try:
            deadline=time.monotonic()+240
            while time.monotonic()<deadline:
                if proc.poll() is not None: raise RuntimeError(f'Server exited {proc.returncode}')
                try:
                    r=http.get(url+'/get_server_info',timeout=3)
                    if r.ok: break
                except Exception: pass
                time.sleep(.4)
            else: raise TimeoutError(url)
            cfg=r.json()
            dump(out/'server-config.json',cfg);record_policy_launch(out,proc.pid,tree)
            assert cfg['dtype']=='bfloat16' and cfg['max_running_requests']==128 and cfg['context_length']==CONTEXT
            assert cfg['max_total_tokens']==TOKENS and cfg['decode_attention_backend']=='flashinfer'
            assert cfg['prefill_attention_backend']=='triton' and cfg['disable_cuda_graph']
            assert cfg['enable_hierarchical_cache']==(arm!='gpu')
            if arm!='gpu': assert cfg['hicache_size']==HOST and cfg['hicache_write_policy']=='write_through' and cfg['enable_holding']
            if arm=='hmm': assert cfg['hmm_cache_prefix_lookahead'] and cfg['hmm_cache_host_lookahead']
            warm=http.post(url+'/generate',json=dict(input_ids=[31997,31999],agent_id='bootstrap',
                        sampling_params=dict(max_new_tokens=1,temperature=0)),timeout=90);warm.raise_for_status()
            assert warm.json()['meta_info']['completion_tokens']==1
            yield url
            after=http.get(url+'/get_server_info',timeout=60);after.raise_for_status()
            dump(out/'internal-after.json',after.json()['internal_states'])
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            except ProcessLookupError:pass

def write_run(folder,rows,summary,log_text=None):
    if log_text is not None:
        def count(pattern):return [int(x) for x in re.findall(pattern,log_text)]
        summary.update(max_observed_decode_batch=max([0,*count(r'Decode batch. #running-req: (\d+)')]),
            max_observed_prefill_batch=max([0,*count(r'Prefill batch. #new-seq: (\d+)')]),
            retraction_log_entries=len(re.findall(r'Retract requests',log_text)),
            actual_device_kv_tokens=count(r'KV Cache is allocated. #tokens: (\d+)'),
            device_host_token_pairs=re.findall(r'device size: (\d+), host size: (\d+)',log_text))
        assert summary['actual_device_kv_tokens']==[TOKENS]
    with (folder/'requests.jsonl').open('x') as f:
        for row in rows: f.write(json.dumps(row,ensure_ascii=False)+'\n')
    dump(folder/'summary.json',summary)

def run(args,mode):
    cohort,train,templates,sources=assets();tok=tokenizer()
    folder=args.out/mode;folder.mkdir(parents=True,exist_ok=False)
    frozen=args.out/'captured-inputs.jsonl'
    model=args.out/'agent-hmm.json'
    manifest=args.out/'capture-manifest.json'
    g=None;trace=None
    if mode!='capture':
        g,trace=read_frozen(frozen,cohort,templates,tok)
        m=json.loads(manifest.read_text())
        assert trace==m['immutable_trace_sha256'] and m['source_hashes']==sources
        assert digest(model.read_bytes())==m['role_model_sha256']
    arm={'capture':'kvflow','gpu':'gpu','kvflow':'kvflow','hmm':'hmm','natural-hmm':'hmm'}[mode]
    if mode=='natural-hmm':g=None
    with service(args.device,arm,folder,model) as url:
        log=folder/'server.log'; start=log.stat().st_size
        rows,summary=run_lanes(url,cohort,templates,tok,arm,g)
        with log.open('rb') as f:f.seek(start);measured=f.read().decode(errors='replace')
        # Keep allocation lines separately, excluding bootstrap and calibration batch shapes.
        with log.open('rb') as f:
            startup=f.read(start).decode(errors='replace')
        measured='\n'.join(x for x in startup.splitlines() if 'KV Cache is allocated' in x or 'host size:' in x)+'\n'+measured
        summary['reference_trace_sha256']=trace;write_run(folder,rows,summary,measured)
        if mode=='capture':
            immutable(frozen,b''.join(capture_line(r) for r in rows))
            _,trace=read_frozen(frozen,cohort,templates,tok)
            cal=folder/'independent-calibration';cal.mkdir()
            tr,cal_summary=run_lanes(url,train,templates,tok,'kvflow')
            write_run(cal,tr,cal_summary)
            # The role fitter sees only ordered role IDs from separate calibration workflows.
            runs={}
            for r in tr:runs.setdefault(r['workflow_id'],[]).append(r['agent'])
            assert list(runs)==[x['workflow_id'] for x in train]
            assert all(seq==list(ROLES) for seq in runs.values())
            fitted=renderer.AgentDistanceHMM.fit(runs.values(),clones=2,iterations=20)
            fitted.save(model,metadata=dict(training_workflow_ids=list(runs),training_log=digest((cal/'requests.jsonl').read_bytes()),
                       observations=len(tr),training_features=['agent'],test_rids_read_by_fitter=False))
            dump(manifest,dict(instances=128,unique_questions=100,repeated_finqa_lines=list(range(1,29)),
                  source_hashes=sources,immutable_trace_sha256=trace,role_model_sha256=digest(model.read_bytes()),
                  requests=len(rows),captured_with='natural original graph KVFlow',train_workflows=8,
                  train_questions_overlap_corpus=False,tokenizer_sha256=digest((MODEL/'tokenizer.json').read_bytes())))
    print(mode,summary['group_makespan_s'],summary['concurrent_inflight_http_peak'],
          summary['max_observed_decode_batch'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=HERE/'runs')
    p.add_argument('--device',required=True)
    p.add_argument('--order',nargs='+',default=['capture','gpu','kvflow','hmm'],choices=['capture','gpu','kvflow','hmm','natural-hmm'])
    a=p.parse_args();a.out=a.out.resolve()
    for mode in a.order:run(a,mode)
