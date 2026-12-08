"""Profile hot prefixes and streaming token timing on the reproduction configuration."""
import concurrent.futures as cf
import hashlib
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pynvml as nv
import requests


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
CANDIDATE = sys.argv[1]
OUT = HERE / CANDIDATE
OUT.mkdir()
argv = json.loads(next(ROOT.glob("experiments/20261208T080838*/launch.json")).read_text())['command']
if CANDIDATE == 'graph':
    argv.remove('--disable-cuda-graph')
    argv += ['--cuda-graph-max-bs', '8']
argv[argv.index('--log-level')+1] = 'warning'
with socket.socket() as port_alloc:
    port_alloc.bind(('127.0.0.1', 0))
    port = port_alloc.getsockname()[1]
argv[argv.index('--port')+1] = str(port)
url = f'http://127.0.0.1:{port}'
(OUT/'command.json').write_text(json.dumps(argv, indent=2)+'\n')
env = dict(os.environ, CUDA_VISIBLE_DEVICES='2')
serverlog = (OUT/'server.log').open('w')
server = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=serverlog, stderr=subprocess.STDOUT, start_new_session=True)
local = threading.local()
def session():
    if not hasattr(local,'client'):
        local.client=requests.Session()
        local.client.trust_env=False
    return local.client
def one(i):
    data={'input_ids':list(range(96))+[i+1000,9],'agent_id':'0','stream':True,
          'sampling_params':{'temperature':0,'max_new_tokens':4,'ignore_eos':True}}
    start = time.monotonic()
    ids = []
    times=[]
    with session().post(url+'/generate', json=data, stream=True, timeout=180) as res:
        res.raise_for_status()
        for line in res.iter_lines(chunk_size=1):
            if line.startswith(b'data: {'):
                msg=json.loads(line[6:])
                for token in msg['output_ids']:
                    times.append(time.monotonic()-start)
                    ids.append(token)
    assert len(times)==4 and msg['meta_info']['completion_tokens']==4
    return dict(i=i,times=times,ids=ids,cache=msg['meta_info']['cached_tokens'],total=time.monotonic()-start)
def sample_gpu(stop, rows):
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByUUID(b'GPU-ba9cd5a9-0f66-774a-3c37-892cf197fb43')
    while not stop.is_set():
        util=nv.nvmlDeviceGetUtilizationRates(gpu)
        rows.append(dict(time=time.monotonic(),gpu_pct=util.gpu,mem_pct=util.memory,sm_mhz=nv.nvmlDeviceGetClockInfo(gpu,nv.NVML_CLOCK_SM),power_W=nv.nvmlDeviceGetPowerUsage(gpu)/1000))
        stop.wait(.04)
def median(xs): return float(np.median(xs))
try:
    for _ in range(450):
        if server.poll() is not None: raise RuntimeError(f'server exited: {server.returncode}')
        try:
            if session().get(url+'/get_model_info',timeout=1).ok: break
        except requests.RequestException: pass
        time.sleep(.5)
    else: raise RuntimeError('Server readiness')
    allstats=[]
    for c in (1,2,8,16):
        with cf.ThreadPoolExecutor(c) as pool:
            list(pool.map(one,range(40000+c*32,40000+c*32+max(12,2*c))))
            telemetry=[]
            stop=threading.Event()
            worker=threading.Thread(target=sample_gpu,args=(stop,telemetry));worker.start()
            start=time.monotonic()
            outputs=list(pool.map(one,range(c*128,c*128+max(48,4*c))))
            wall=time.monotonic()-start
            stop.set(); worker.join()
        (OUT/f'gpu-{c}.json').write_text(json.dumps(telemetry)+'\n')
        (OUT/f'replies-{c}.json').write_text(json.dumps(outputs)+'\n')
        stats=dict(concurrency=c,requests=len(outputs),rps=len(outputs)/wall,ttft_ms=median([r['times'][0]*1000 for r in outputs]),itls_ms=[median([1000*(r['times'][ix]-r['times'][ix-1]) for r in outputs]) for ix in (1,2,3)],end_ms=median([1000*r['total'] for r in outputs]),median_cached=median([r['cache'] for r in outputs]),outputs_sha=hashlib.sha256(json.dumps([r['ids'] for r in outputs]).encode()).hexdigest(),gpu_pct=median([r['gpu_pct'] for r in telemetry]),memory_busy_pct=median([r['mem_pct'] for r in telemetry]),clock_mhz=median([r['sm_mhz'] for r in telemetry]),power_W=median([r['power_W'] for r in telemetry]))
        print(stats,flush=True); allstats.append(stats)
        (OUT/'summary.json').write_text(json.dumps(allstats,indent=2)+'\n')
finally:
    if server.poll() is None:
        os.killpg(server.pid,signal.SIGTERM)
        try: server.wait(timeout=20)
        except subprocess.TimeoutExpired: os.killpg(server.pid,signal.SIGKILL); server.wait()
    serverlog.close()
