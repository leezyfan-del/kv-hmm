"""Replay the checked-in Fig. 4 token streams, with one process per cache policy."""
import argparse
from array import array
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

import requests

here = Path(__file__).resolve().parent
root = here.parents[3]
sys.path.insert(0, str(root/'scripts'))
from accept import post
from bench_active_hmm import update_graph, write_json
from run_active_hmm import record_policy_launch

def sha(data):
    return hashlib.sha256(data).hexdigest()

def prompt_digest(ids):
    words = array('I', ids)
    assert words.itemsize == 4
    if sys.byteorder != 'little':
        words.byteswap()
    return sha(words.tobytes())

def load_profile(name):
    manifest = root/'datasets/synthetic/manifest.json'
    profile = next(row for row in json.loads(manifest.read_text()) if row['profile'] == name and name.startswith('fig4-'))
    path = manifest.parent/profile['file']
    data = path.read_bytes()
    assert sha(data) == profile['sha256'], f"Trace changed: {path}"
    decoded = gzip.decompress(data)
    lines = decoded.splitlines()
    assert len(lines) == profile['workflows'] == 1
    workflow = json.loads(lines[0])
    agents, stages, rounds = workflow['agents'], workflow['stages'], workflow['runs']
    assert len(rounds) == profile['rounds'] == 10 and len(stages) == profile['stages'] == 10
    assert all(len(s) == profile['branches'] for s in stages)
    assert set(agents) == {role for stage in stages for role in stage}
    assert all(len(v) == profile['fixed_tokens'] for v in agents.values())
    prepared = []
    for ri, steps in enumerate(rounds):
        assert len(steps) == len(stages)
        current = []
        for si, step in enumerate(steps):
            role = step['agent']
            assert role in stages[si] and len(step['suffix']) == profile['dynamic_tokens']
            ids = agents[role] + step['suffix']
            current.append((role, ids, prompt_digest(ids)))
        prepared.append(current)
    assert sum(map(len,prepared)) == profile['requests']
    return profile, agents, stages, prepared, sha(decoded)

def generate(session, url, ids, role, count, **extra):
    data = post(session, url, '/generate', dict(input_ids=ids,agent_id=role,
                sampling_params=dict(temperature=0,ignore_eos=True,max_new_tokens=count),**extra), timeout=300)
    meta = data['meta_info']
    assert meta['prompt_tokens'] == len(ids) and meta['completion_tokens'] == len(data['output_ids']) == count
    assert meta['finish_reason']['type'] == 'length'
    return data

def replay(args, profile, agents, stages, prepared, url, out, arm):
    policy = arm.removesuffix('-evict')
    rows = []
    rounds = []
    updates = 0
    with requests.Session() as session:
        session.trust_env = False
        response = session.get(url+'/get_server_info',timeout=60)
        response.raise_for_status()
        cfg = response.json()
        write_json(out/'server-config.json',cfg)
        assert bool(cfg['enable_hierarchical_cache']) == (arm != 'gpu')
        if policy in ('kvflow','hmm'):
            assert cfg['enable_holding'] and cfg['disable_prefetch'] == arm.endswith('-evict')
            assert not cfg['disable_kv_pf']
        for role, tokens in agents.items():
            for _ in range(2):
                generate(session,url,tokens,role,1)
        with (out/'requests.jsonl').open('x') as stream:
            for ri, steps in enumerate(prepared[:args.rounds]):
                round_rows = []
                wid = f"{profile['profile']}-invocation-{ri+1}"
                start = time.perf_counter()
                try:
                    for si, (role, ids, digest) in enumerate(steps):
                        rid = f'{wid}-stage-{si+1}'
                        t = time.perf_counter()
                        if policy == 'kvflow':
                            update_graph(session,url,stages,si,role,updates)
                            updates += 1
                        after_graph = time.perf_counter()
                        extra = dict(rid=rid)
                        if policy == 'hmm':
                            extra['workflow_id'] = wid
                        result = generate(session,url,ids,role,profile['new_tokens'],**extra)
                        end = time.perf_counter()
                        meta = result['meta_info']
                        round_rows.append(dict(round=ri+1,stage=si+1,rid=rid,agent=role,
                                  prompt_sha256=digest,prompt_tokens=meta['prompt_tokens'],
                                  output_ids=result['output_ids'],finish_reason=meta['finish_reason'],
                                  cached_tokens=meta['cached_tokens'],graph_s=after_graph-t,
                                  generate_s=end-after_graph))
                    elapsed = time.perf_counter()-start
                    rounds.append(elapsed)
                    rows.extend(round_rows)
                finally:
                    # Preserve completed HTTP replies when a later step loses the service.
                    for row in round_rows:
                        stream.write(json.dumps(row)+'\n')
                    stream.flush()
        after = session.get(url+'/get_server_info',timeout=60)
        after.raise_for_status()
        write_json(out/'internal-after.json',after.json()['internal_states'])
    assert updates == (10*args.rounds if policy=='kvflow' else 0)
    return dict(arm=arm, rounds=len(rounds), round_latency_s=rounds, first_round_s=rounds[0],
            warm_round_mean_s=statistics.mean(rounds[1:]) if len(rounds)>1 else None,
            ten_round_series_s=sum(rounds), mean_round_s=statistics.mean(rounds),
            within_series_round_sd_s=statistics.stdev(rounds) if len(rounds)>1 else None,
            requests=len(rows), generated_tokens=sum(len(r['output_ids']) for r in rows),
            graph_updates=updates, prompt_count_by_round=[10]*args.rounds,
            cached_tokens=sum(r['cached_tokens'] for r in rows))

def run_arm(args, name, arm, rep):
    profile, agents, stages, prepared, raw_sha = load_profile(name)
    policy = arm.removesuffix('-evict')
    backend = args.candidate if policy=='hmm' else args.baseline
    if subprocess.check_output(['git','-C',str(backend),'status','--porcelain']).strip():
        raise ValueError('Use a clean frozen source checkout')
    model_file = here/'training'/f"b{profile['branches']}.model.json"
    model_spec = json.loads((root/'models'/args.model/'config.json').read_text())
    context = profile['fixed_tokens']+profile['dynamic_tokens']+profile['new_tokens']+32
    slots = args.tokens or 3*context
    layers = 22 if args.model=='Qwen2.5-32B' else model_spec['num_hidden_layers']
    dim = model_spec.get('head_dim',model_spec['hidden_size']//model_spec['num_attention_heads'])
    size = 4*dim*model_spec['num_key_value_heads']*layers*profile['fixed_tokens']*len(agents)
    host = args.host_gib or max(2,math.ceil(1.5*size/2**30))
    out = args.out/name/f'{rep:02}-{arm}'
    out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    url = f'http://127.0.0.1:{port}'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, KVFLOW_CONTEXT=str(context),
               KVFLOW_TOKENS=str(slots), KVFLOW_HOST_GIB=str(host), KVFLOW_PORT=str(port),
               KVFLOW_LOG_LEVEL='info', PYTHONPATH=f'{backend}/python:{backend}:'+os.environ.get('PYTHONPATH',''))
    command = [root/'scripts/serve.sh',args.model,'kvflow' if policy in ('kvflow','hmm') else arm]
    if arm.endswith('-evict'):
        command.append('--disable-prefetch')
    if policy=='hmm':
        trained = json.loads(model_file.read_text())
        assert set(trained['agents']) == set(agents) and trained['metadata']['test_files_read'] is False
        command += ['--hmm-cache-model',str(model_file),'--hmm-cache-prefix-lookahead','--hmm-cache-host-lookahead']
    write_json(out/'spec.json',dict(profile=name,source_gzip_sha256=profile['sha256'],source_jsonl_sha256=raw_sha,
        prepared_prompt_series_sha256=sha(''.join(d for seq in prepared[:args.rounds] for _,_,d in seq).encode()),
        model=args.model,gpu=args.device,context=context,gpu_slots=slots,host_gib=host,rounds=args.rounds,
        warmup_per_agent=2,temperature=0,runner_sha256=sha(Path(__file__).read_bytes()),
        trained_role_model_sha256=sha(model_file.read_bytes()) if policy=='hmm' else None))
    with (out/'server.log').open('w') as log:
        proc = subprocess.Popen(command,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            for _ in range(600):
                if proc.poll() is not None:
                    raise RuntimeError(f'Server exited {proc.returncode}; see {out}/server.log')
                try:
                    if requests.get(url+'/get_model_info',timeout=2).ok:
                        break
                except requests.ConnectionError:
                    pass
                time.sleep(1)
            else:
                raise TimeoutError(url)
            record_policy_launch(out,proc.pid,backend)
            summary = replay(args,profile,agents,stages,prepared,url,out,arm)
            write_json(out/'summary.json',summary)
            print(name,arm,summary['round_latency_s'],flush=True)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',nargs='+',required=True)
    parser.add_argument('--order',nargs='+',choices=['kvflow','hmm','gpu','hicache','kvflow-evict','hmm-evict'],default=['kvflow','hmm','gpu'])
    parser.add_argument('--device',required=True)
    parser.add_argument('--rounds',type=int,choices=range(1,11),default=10)
    parser.add_argument('--start',type=int,default=1)
    parser.add_argument('--host-gib',type=int)
    parser.add_argument('--tokens',type=int)
    parser.add_argument('--model',default='Meta-Llama-3.1-8B')
    parser.add_argument('--baseline',type=Path,default=root/'runtime/kvflow-ab-baseline')
    parser.add_argument('--candidate',type=Path,default=root/'runtime/kvflow-hmm-confirmed')
    parser.add_argument('--out',type=Path,default=here/'runs-8b')
    args=parser.parse_args()
    if args.model=='Qwen2.5-32B' and any(arm.startswith('hmm') for arm in args.order):
        parser.error('Use paper-matched/pp3/run_pp.py for the dedicated Qwen2.5-32B pipeline experiment.')
    for name in args.profile:
        for rep,arm in enumerate(args.order,args.start):
            run_arm(args,name,arm,rep)

if __name__=='__main__':
    main()
