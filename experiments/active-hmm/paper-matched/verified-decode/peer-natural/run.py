"""Nonstreaming PEER cascades constructed independently per server, FinQA lines 27–32."""
import argparse
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import time

import requests
import yaml
from transformers import AutoTokenizer

here=Path(__file__).resolve().parent
root=here.parents[4]
sys.path.insert(0,str(root/'scripts'))
from run_active_hmm import record_policy_launch
from bench_active_hmm import write_json

peer_path=root/'experiments/active-hmm/peer/run.py'
spec=importlib.util.spec_from_file_location("natural_peers",peer_path)
peer=importlib.util.module_from_spec(spec)
spec.loader.exec_module(peer)
data=root/'datasets/peer'
policy=root/'experiments/active-hmm/peer/peer-agent.json'
model_path=root/'models/Meta-Llama-3.1-8B'
digest=lambda data: hashlib.sha256(data).hexdigest()
rows_to_use=range(27,33)


def replay(url,out,mode):
    tok=AutoTokenizer.from_pretrained(model_path,local_files_only=True)
    finqa=data/'v20240704/FinQA.jsonl'
    assert digest(finqa.read_bytes())=='e59b552851b17527ba2003654f3b0918962a5d46058342852f2978d654e366c8'
    questions=[json.loads(v)['text'] for v in finqa.read_text().splitlines()]
    templates={}
    manifest=json.loads((data/'manifest.json').read_text())['files']
    for role in peer.ROLES:
        name=f'templates/{role}.yaml'
        b=(data/name).read_bytes()
        assert digest(b)==next(x['sha256'] for x in manifest if x['path']==name)
        raw=yaml.safe_load(b)
        templates[role]='\n\n'.join(raw[k].rstrip() for k in ('introduction','target','instruction'))
    train_owners=json.loads(policy.read_text())['metadata']['training_workflows']
    assert len(train_owners)==8 and all(int(s.rsplit('-',1)[1])<27 for s in train_owners)
    statistics={}
    samples=[]
    with requests.Session() as session,(out/'requests.jsonl').open('x',buffering=1) as log:
        session.trust_env=False
        def config():
            r=session.get(url+'/get_server_info',timeout=90);r.raise_for_status();return r.json()
        cfg=config()
        write_json(out/'server-config.json',cfg)
        assert cfg['disable_overlap_schedule'] and cfg['disable_cuda_graph'] and cfg['page_size']==1
        assert cfg['max_running_requests']==32 and cfg['decode_attention_backend']=='flashinfer'
        assert cfg['max_total_num_tokens']==1536 and cfg['context_length']==1536
        assert cfg['enable_hierarchical_cache'] and cfg['enable_holding']
        def generate(body):
            r=session.post(url+'/generate',json=body,timeout=180)
            r.raise_for_status();v=r.json()
            if 'error' in v: raise RuntimeError(v['error'])
            return v
        generate(dict(input_ids=[31997,31999],agent_id='warmup',stream=False,
                      sampling_params=dict(temperature=0,max_new_tokens=1)))
        before=config()['internal_states'][0]
        started=time.perf_counter()
        tick=0
        for line in rows_to_use:
            question=questions[line-1];owner=f'peer-verified-{line:03}';previous={};provider={}
            for ordinal,role in enumerate(peer.ROLES):
                rid=f'{owner}-{role}'
                prompt=peer.render(templates[role],role,question,previous)
                if ordinal:
                    source=peer.ROLES[ordinal-1]
                    assert previous[source] in prompt
                ids=tok.encode(prompt,add_special_tokens=True)
                assert len(ids)+64<=1536
                body=dict(workflow_id=owner,rid=rid,agent_id=role,input_ids=ids,stream=False,
                          sampling_params=dict(temperature=0,max_new_tokens=64,ignore_eos=False))
                t=time.perf_counter()
                if mode.startswith('kvflow'):
                    peer.graph_update(session,url,ordinal,tick);tick+=1
                tgraph=time.perf_counter()
                reply=generate(body)
                end=time.perf_counter()
                meta=reply['meta_info'];out_ids=reply['output_ids']
                assert meta['id']==rid and meta['prompt_tokens']==len(ids)
                assert meta['completion_tokens']==len(out_ids) and 0<len(out_ids)<=64
                finish=meta['finish_reason'];assert finish['type'] in ['stop','length']
                text=tok.decode(out_ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                dep=provider[peer.ROLES[ordinal-1]] if ordinal else None
                previous[role]=text;provider[role]=rid
                row=dict(finqa_line=line,workflow_id=owner,rid=rid,agent=role,stage=ordinal,
                         predecessor=dep,prompt=prompt,question=question,input_ids=ids,output_ids=out_ids,
                         output_text=text,prompt_sha256=digest(json.dumps(ids).encode()),
                         cached_tokens=meta['cached_tokens'],finish_reason=finish,
                         last_generated_id=out_ids[-1],graph_s=tgraph-t if mode.startswith('kvflow') else 0,
                         generate_s=end-tgraph,stage_wall_s=end-t)
                samples.append(row);log.write(json.dumps(row,ensure_ascii=False)+'\n')
        elapsed=time.perf_counter()-started
        after=config()['internal_states'][0]
        for field in ['hmm_cache_stats','verified_decode_stats']:
            ends=after.get(field,{})
            starts=before.get(field,{})
            statistics[field]={k:v-starts.get(k,0) for k,v in ends.items()}
    write_json(out/'internal-before.json',before);write_json(out/'internal-after.json',after)
    summary=dict(arm=mode,finqa_lines=list(rows_to_use),elapsed_s=elapsed,
                 finish_counts=dict(Counter(r['finish_reason']['type'] for r in samples)),
                 stop_details=dict(Counter(str(r['finish_reason']) for r in samples if r['finish_reason']['type']=='stop')),
                 graph_updates=tick,graph_seconds=sum(r['graph_s'] for r in samples),
                 prompt_tokens=sum(len(r['input_ids']) for r in samples),
                 output_tokens=sum(len(r['output_ids']) for r in samples),
                 requests=len(samples),cached_tokens=sum(r['cached_tokens'] for r in samples),**statistics)
    write_json(out/'summary.json',summary)
    print(summary,flush=True)


def serve(mode,cohort):
    out=here/cohort/mode;out.mkdir(parents=True,exist_ok=False)
    is_reference = mode in ('hmm-reference', 'kvflow-reference')
    if is_reference:
        tree = root/'runtime/kvflow-hmm-verify-reference'
    else:
        tree = root/'runtime'/('kvflow-ab-baseline' if mode == 'kvflow' else 'kvflow-hmm-verify-decode')
    git=lambda *cmd:subprocess.check_output(['git','-C',str(tree),*cmd],text=True).strip()
    assert not git('status','--porcelain')
    expected = '1224da8efbd4c75ee84d20815ac171ccb25939d8' if mode == 'kvflow' else 'a962654632a675f6d147807ab2c5fc2882e156db'
    if is_reference:
        expected = (here/'reference-source-sha.txt').read_text().strip()
    assert git('rev-parse','HEAD') == expected, 'Run requires the frozen measured source'
    with socket.socket() as s:
        s.bind(('127.0.0.1',0));port=s.getsockname()[1]
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',KVFLOW_CONTEXT='1536',KVFLOW_TOKENS='1536',
             KVFLOW_HOST_GIB='2',KVFLOW_PORT=str(port),KVFLOW_LOG_LEVEL='info',PYTHONPATH=f'{tree}/python:{tree}')
    cmd=[root/'scripts/serve.sh','Meta-Llama-3.1-8B','kvflow','--max-running-requests','32',
         '--disable-overlap-schedule','--page-size','1']
    if mode not in ('kvflow','kvflow-reference'):
        cmd+=['--hmm-cache-model',policy,'--hmm-cache-prefix-lookahead']
    if mode == 'hmm-verified' or is_reference:
        cmd+=['--verified-repeat-tokens','31']
    if is_reference:
        cmd+=['--verified-repeat-gate','reference']
    write_json(out/'spec.json',dict(command=list(map(str,cmd)),source=git('rev-parse','HEAD'),
        role_model_sha=digest(policy.read_bytes()),finqa_sha256=digest((data/'v20240704/FinQA.jsonl').read_bytes()),
        lines=list(rows_to_use),stream=False,eos=True,limit=64,graph=mode in ('kvflow','kvflow-reference'),device=0))
    with (out/'server.log').open('w') as log:
        proc=subprocess.Popen(cmd,cwd=root,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            url=f'http://127.0.0.1:{port}'
            deadline=time.monotonic()+180
            while time.monotonic()<deadline:
                if proc.poll() is not None:raise RuntimeError(f'Server exited {proc.returncode}')
                try:
                    if requests.get(url+'/get_model_info',timeout=2).ok:break
                except requests.RequestException:pass
                time.sleep(.5)
            else:raise TimeoutError('Startup')
            record_policy_launch(out,proc.pid,tree)
            replay(url,out,mode)
        except Exception as e:
            write_json(out/'error.json',{'error':str(e)});raise
        finally:
            try:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL);proc.wait()
            except ProcessLookupError:
                pass


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--cohort',default='heldout')
    p.add_argument('--arm',nargs='+',choices=['kvflow','hmm','hmm-verified','hmm-reference','kvflow-reference'],default=['kvflow','hmm','hmm-verified'])
    args=p.parse_args()
    for mode in args.arm:serve(mode,args.cohort)
