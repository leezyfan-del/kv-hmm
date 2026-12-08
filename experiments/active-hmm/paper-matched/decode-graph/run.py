"""Replay the 2 x 2 cache-policy and decode-execution experiment in a predeclared order."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import requests

HERE = Path(__file__).resolve().parent
FIG4 = HERE.parent / 'fig4'
ROOT = HERE.parents[3]
PROFILE = 'fig4-8192-32-b1'
TRACE_SHA = '2b9f844f3d444cf12887e2d1001a864663a8d518e5b1e971b10efdd1869b30e6'
REFERENCE = FIG4/'runs-8b'/PROFILE
REF_ARMS = {'kvflow':'01-kvflow','hmm':'02-hmm'}
spec = importlib.util.spec_from_file_location('fixed_fig4', FIG4/'run.py')
fig4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fig4)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text())


def lock():
    profile, _, _, prepared, _ = fig4.load_profile(PROFILE)
    assert profile['sha256'] == TRACE_SHA and profile['requests'] == 100
    order = ['kvflow-eager','hmm-eager','kvflow-b1','hmm-b1']
    random.Random('decode-graph:'+TRACE_SHA).shuffle(order)
    ref = {a:load(REFERENCE/r/'launch.json') for a,r in REF_ARMS.items()}
    for info in ref.values():
        git = ['git','-C',info['source_tree']]
        assert not subprocess.check_output([*git,'status','--porcelain']).strip()
        assert subprocess.check_output([*git,'rev-parse','HEAD'],text=True).strip() == info['source_commit']
    cfg = dict(profile=PROFILE, trace_sha256=TRACE_SHA, ordered_prompt_hash=fig4.sha(''.join(d for seq in prepared for _,_,d in seq).encode()),
        model='Meta-Llama-3.1-8B', physical_gpu=2, input_tokens=8224, output_tokens=32,
        mode='greedy, BF16, serial 10 invocations x 10 stages, no EOS early-stop', warmup_per_role=2,
        rounds=10, requests=100, capture_batch_sizes=[1], cuda_graph_max_bs=1,
        source_commits={a:v['source_commit'] for a,v in ref.items()}, model_sha=sha(FIG4/'training/b1.model.json'),
        reference_launch={a:sha(REFERENCE/r/'launch.json') for a,r in REF_ARMS.items()},
        fig4_replay_sha=sha(FIG4/'run.py'), registered_order=order,
        order_rule="Shuffle [kvflow-eager,hmm-eager,kvflow-b1,hmm-b1] with Python Random seeded by 'decode-graph:'+trace_sha256; a single full run per cell, no cherry-picked retries.",
        estimands=['eager baseline / CUDA baseline','eager HMM / CUDA HMM','CUDA baseline / CUDA HMM','eager baseline / eager HMM'],
        main_metric='elapsed wall time of all 10 serial 10-stage workflows; includes application graph updates; excludes capture and prefix warmup',
        strict_equality='individually compare all input digests, role and stop reason; check each output token across all four modes and against prior nonstream reference',
        common_budget=dict(gpu_token_slots=24864,host_decimal_gb=15,ctx=8288,max_running=8,chunked_prefill=1024))
    p = HERE/'design.json'
    if p.exists():
        assert load(p)==cfg
    else:
        fig4.write_json(p,cfg)
    return order


def run(label, n):
    mode, decoding = label.split('-')
    source = load(REFERENCE/REF_ARMS[mode]/'launch.json')
    command = source['command'][:]
    assert command.count('--disable-cuda-graph') == 1
    if decoding == 'b1':
        command.remove('--disable-cuda-graph')
    command += ['--cuda-graph-bs','1','--cuda-graph-max-bs','1']
    with socket.socket() as unused:
        unused.bind(('127.0.0.1',0))
        port = unused.getsockname()[1]
    command[command.index('--port')+1] = str(port)
    path = HERE/f'{n:02d}-{label}'
    path.mkdir(exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='2', PYTHONPATH=source['source_tree']+'/python:'+source['source_tree']+':'+os.environ.get('PYTHONPATH',''))
    profile, agents, stages, prepared, _ = fig4.load_profile(PROFILE)
    start = time.monotonic()
    with (path/'server.log').open('w') as log, requests.Session() as http:
        http.trust_env = False
        proc = subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        url = f'http://127.0.0.1:{port}'
        try:
            while time.monotonic() < start+400:
                if proc.poll() is not None:
                    raise RuntimeError(f'Backend terminated {proc.returncode} before readiness')
                try:
                    res = http.get(url+'/get_server_info',timeout=3)
                    if res.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError('start-up')
            ready = time.monotonic()-start
            cfg = res.json()
            assert cfg['disable_cuda_graph'] == (decoding=='eager') and cfg['cuda_graph_bs']==[1]
            assert cfg['max_total_tokens']==24864 and cfg['hicache_size']==15
            fig4.record_policy_launch(path,proc.pid,Path(source['source_tree']))
            summary = fig4.replay(SimpleNamespace(rounds=10),profile,agents,stages,prepared,url,path,mode)
            summary.update(label=label,source_commit=source['source_commit'],seconds_to_ready=ready)
            fig4.write_json(path/'summary.json',summary)
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid,signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid,signal.SIGKILL)
                    proc.wait()
    logs = (path/'server.log').read_text(errors='replace')
    states = re.findall(r'Decode batch\.[^\n]*?cuda graph: (True|False)',logs)
    captured = bool(re.search(r'Capture cuda graph bs \[1\]',logs))
    evidence = dict(logged_decode_batches=len(states),graph_true=states.count('True'),graph_false=states.count('False'),
                    capture_logged=captured)
    fig4.write_json(path/'capture-evidence.json',evidence)
    assert states and all(state == ('True' if decoding=='b1' else 'False') for state in states)
    assert captured == (decoding=='b1')
    assert not any(k in logs for k in ['Traceback (most recent call last)', 'Error during load operation'])
    print(label,summary['ten_round_series_s'],evidence,flush=True)


if __name__ == '__main__':
    order = lock()
    status = {}
    for n, label in enumerate(order, 1):
        try:
            run(label,n)
            status[label] = {'complete':True}
        except Exception as exc:
            import traceback
            traceback.print_exc()
            status[label] = {'complete':False, 'error':repr(exc)}
        fig4.write_json(HERE/'status.json',status)
    sys.exit(0 if all(row['complete'] for row in status.values()) else 1)
