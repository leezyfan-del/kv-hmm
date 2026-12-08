"""Frozen natural cascade after critical-row B1 reconstruction, followed by independent held-out rows on equivalence."""
import json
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
import run as natural
from report import compare

root=natural.root
reference='470096a35f17d95c05226f8639e34b2efd27e05f'
baseline='1224da8efbd4c75ee84d20815ac171ccb25939d8'


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def serve(name,first,folder,*,device=0,gate='reference',width=31,candidate=None,revision=reference):
    graph=name.startswith('kvflow')
    tree=(root/'runtime/kvflow-ab-baseline' if name=='kvflow'
          else candidate or root/'runtime/kvflow-hmm-verify-repair')
    git=lambda *args:subprocess.check_output(['git','-C',str(tree),*args],text=True).strip()
    assert not git('status','--porcelain') and git('rev-parse','HEAD') == (baseline if name=='kvflow' else revision)
    out=here/folder/name;out.mkdir(parents=True,exist_ok=False)
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device), KVFLOW_CONTEXT='1536', KVFLOW_TOKENS='1536',
             KVFLOW_HOST_GIB='2', KVFLOW_PORT=str(port), KVFLOW_LOG_LEVEL='info',PYTHONPATH=f'{tree}/python:{tree}')
    cmd=[root/'scripts/serve.sh','Meta-Llama-3.1-8B','kvflow','--max-running-requests','32','--disable-overlap-schedule','--page-size','1']
    if not graph:cmd+=['--hmm-cache-model',natural.policy,'--hmm-cache-prefix-lookahead']
    if name!='kvflow':cmd+=['--verified-repeat-tokens',str(width),'--verified-repeat-gate',gate,'--verified-repeat-refresh']
    natural.rows_to_use=range(first,first+6)
    natural.write_json(out/'spec.json',dict(commit=git('rev-parse','HEAD'),graph=graph,command=list(map(str,cmd)),finqa=list(natural.rows_to_use),device=device))
    with (out/'server.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            url=f'http://127.0.0.1:{port}';deadline=time.monotonic()+180
            ready=requests.Session()
            ready.trust_env=False
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError(f'Server exited {proc.returncode}')
                try:
                    if ready.get(url+'/get_model_info',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError('Startup')
            natural.record_policy_launch(out,proc.pid,tree)
            natural.replay(url,out,name)
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM);proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            except ProcessLookupError:pass


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--series',default='measured')
    args=p.parse_args()
    folder=args.series+'/27-32'
    for arm in ['hmm-refresh','kvflow-refresh']:serve(arm,27,folder)
    expected=rows(here.parent/'heldout/kvflow/requests.jsonl')
    results={}
    for arm in ['hmm-refresh','kvflow-refresh']:
        rec=compare(expected,rows(here/folder/arm/'requests.jsonl'));results[arm]=rec
    natural.write_json(here/folder/'pairs.json',results)
    if all(not a['differing_requests'] for a in results.values()):
        folder=args.series+'/33-38'
        for arm in ['kvflow','hmm-refresh']:serve(arm,33,folder)
        natural.write_json(here/folder/'pairs.json',compare(rows(here/folder/'kvflow/requests.jsonl'),rows(here/folder/'hmm-refresh/requests.jsonl')))


if __name__=='__main__':main()
