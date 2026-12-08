"""Rebuild five worktree-independent clocks using the PEER 27–32 locked natural workload."""
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time
import argparse
import requests

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from run import root, replay, policy, write_json, record_policy_launch


def run(arm, series):
    tree=root/'runtime/kvflow-hmm-verify-investigate'
    assert not subprocess.check_output(['git','-C',str(tree),'status','--porcelain'])
    out=here/series/arm
    out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ, CUDA_VISIBLE_DEVICES='0', KVFLOW_CONTEXT='1536', KVFLOW_TOKENS='1536',
             KVFLOW_HOST_GIB='2', KVFLOW_PORT=str(port), KVFLOW_LOG_LEVEL='info',
             KVFLOW_VERIFY_DIAG=str(out/'scores.jsonl'),PYTHONPATH=f'{tree}/python:{tree}')
    cmd=[root/'scripts/serve.sh','Meta-Llama-3.1-8B','kvflow','--max-running-requests','32',
         '--disable-overlap-schedule','--page-size','1','--hmm-cache-model',policy,'--hmm-cache-prefix-lookahead']
    if arm=='hmm-reference':
        cmd+=['--verified-repeat-tokens','31','--verified-repeat-gate','reference']
    with (out/'server.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            url=f'http://127.0.0.1:{port}'
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError(f'Server exited {proc.returncode}')
                try:
                    if requests.get(url+'/get_model_info',timeout=2).ok:break
                except requests.RequestException: pass
                time.sleep(.5)
            else: raise TimeoutError('Startup')
            record_policy_launch(out,proc.pid,tree)
            replay(url,out,arm)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            except ProcessLookupError: pass


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--arm',nargs='+',default=['hmm-reference','hmm'])
    p.add_argument('--series',default='replay')
    a=p.parse_args()
    for arm in a.arm:run(arm,a.series)
