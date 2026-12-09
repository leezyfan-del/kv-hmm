"""Run the checked-in Fig. 4 stream on the local three-stage Qwen pipeline."""
import argparse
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

here = Path(__file__).resolve().parent
root = here.parents[3]
sys.path.insert(0, str(here.parent / 'fig4'))
from run import load_profile, record_policy_launch, replay, write_json

BASELINE = '1224da8efbd4c75ee84d20815ac171ccb25939d8'
CANDIDATE = (here/'revision.txt').read_text().strip()


def stop(proc):
    try:
        os.killpg(proc.pid,signal.SIGTERM)
        proc.wait(timeout=20)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGKILL)
        proc.wait()
    except ProcessLookupError:
        pass


def run_arm(args, arm):
    profile, agents, stages, prepared, content_hash = load_profile(args.profile)
    policy = 'kvflow' if arm in ('kvflow','graph-verified') else 'hmm'
    tree = root/'runtime/kvflow-ab-baseline' if arm=='kvflow' else args.candidate_source
    revision = subprocess.check_output(['git','-C',str(tree),'rev-parse','HEAD'], text=True).strip()
    assert revision == (BASELINE if arm=='kvflow' else args.candidate_revision)
    assert not subprocess.check_output(['git','-C',str(tree),'status','--porcelain']).strip()
    model = here.parent/'fig4/training'/f"b{profile['branches']}.model.json"
    roles = json.loads(model.read_text())
    assert set(roles['agents']) == set(agents) and roles['metadata']['test_files_read'] is False
    out = here / args.cohort / arm
    out.mkdir(parents=True, exist_ok=False)
    context = profile['fixed_tokens'] + profile['dynamic_tokens'] + profile['new_tokens'] + 32
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0))
        port = sock.getsockname()[1]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0,1,2', KVFLOW_TOKENS=str(args.tokens),
               KVFLOW_HOST_GIB=str(args.host_gb), KVFLOW_CONTEXT=str(context),
               KVFLOW_PORT=str(port), KVFLOW_LOG_LEVEL='info', PYTHONPATH=f'{tree}/python:{tree}')
    command = [root/'scripts/serve.sh','Qwen2.5-32B','kvflow',
               '--max-running-requests','1','--max-micro-batch-size','1','--page-size','1',
               '--watchdog-timeout','90','--dist-timeout','120']
    if policy == 'hmm':
        command += ['--hmm-cache-model',str(model),'--hmm-cache-prefix-lookahead']
    if arm in ('verified','graph-verified'):
        command += ['--verified-repeat-tokens',str(args.width),'--verified-repeat-gate',args.gate]
    weight_lock=root/'configs/models.lock.json'
    weights=next(entry for entry in json.loads(weight_lock.read_bytes()) if entry['repo']=='Qwen/Qwen2.5-32B')
    write_json(out/'spec.json',dict(profile=profile,source_jsonl_sha256=content_hash,backend=revision,
               model='Qwen2.5-32B',weight_revision=weights['revision'],weight_lock_sha256=hashlib.sha256(weight_lock.read_bytes()).hexdigest(),
               dtype='bfloat16',pp_partition=[21,22,21],role_hmm_sha256=hashlib.sha256(model.read_bytes()).hexdigest() if policy=='hmm' else None,
               gpu_token_budget_per_stage=args.tokens,host_decimal_gb_per_stage=args.host_gb,
               warmup_per_role=2,stages=10,rounds=args.rounds,command=list(map(str,command))))
    url=f'http://127.0.0.1:{port}'
    with (out/'server.log').open('w') as log:
        proc = subprocess.Popen(command,env=env,cwd=root,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            local_http = requests.Session()
            local_http.trust_env = False
            deadline = time.monotonic()+300
            while time.monotonic()<deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f'Process exited {proc.returncode} in {out}')
                try:
                    if local_http.get(url+'/get_model_info',timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(.5)
            else:
                raise TimeoutError(f'Startup timeout in {out}')
            record_policy_launch(out,proc.pid,tree)
            startup = (out/'server.log').read_text(errors='replace')
            device_slots = list(map(int,re.findall(r"KV Cache is allocated\. #tokens: (\d+)", startup)))
            host_slots = [list(map(int,pair)) for pair in re.findall(r"device size: (\d+), host size: (\d+)", startup)]
            write_json(out/'pool-sizes.json',dict(allocated_gpu_tokens=device_slots,
                                                  device_host_token_pairs=host_slots))
            if len(device_slots)!=3 or len(host_slots)!=3 or any(n!=args.tokens for n in device_slots):
                raise RuntimeError(f'GPU KV budget capped during allocation: {device_slots}; requested {args.tokens}')
            result = replay(args,profile,agents,stages,prepared,url,out,policy)
            cfg = json.loads((out/'server-config.json').read_text())
            assert cfg['pp_size'] == 3 and cfg['max_running_requests'] == cfg['max_micro_batch_size'] == 1
            assert cfg['dtype']=='bfloat16' and cfg['decode_attention_backend']=='flashinfer'
            states=json.loads((out/'internal-after.json').read_text())
            stats=[s['verified_decode_stats'] for s in states if 'verified_decode_stats' in s]
            if arm in ('verified','graph-verified'):
                assert cfg['verified_repeat_tokens']==args.width and cfg['verified_repeat_gate']==args.gate
                result['verification_stats_as_reported']=stats
                result['executed_multirow']=any(v.get('pp_max_virtual_rows',0)>1 for v in stats)
                result['committed_extra_tokens']=max((v.get('extra_tokens',0) for v in stats),default=0)
            if arm=='graph-verified':
                assert not cfg['hmm_cache_model'] and not cfg['hmm_cache_prefix_lookahead']
                assert result['graph_updates']==10*args.rounds
            result.update(expected_requests=args.rounds*10,expected_tokens=args.rounds*10*profile['new_tokens'])
            write_json(out/'summary.json',result)
            print(arm,result['ten_round_series_s'],flush=True)
        except Exception as error:
            write_json(out/'error.json',dict(type=type(error).__name__,message=str(error)))
            raise
        finally:
            stop(proc)


def compare(args):
    data={}
    for out in (here/args.cohort).iterdir():
        if (out/'summary.json').is_file():
            data[out.name] = ([json.loads(x) for x in (out/'requests.jsonl').read_text().splitlines()],
                              json.loads((out/'summary.json').read_text()))
    if args.profile=='fig4-4096-32-b1' and args.tokens==10240 and args.host_gb==8:
        for mode in ('kvflow', 'gpu'):
            archive=here.parent/'pp3/series-10240'/mode
            archived=[json.loads(x) for x in (archive/'requests.jsonl').read_text().splitlines()]
            meta=json.loads((archive/'summary.json').read_text())
            ref=archived[:args.rounds*10]
            data[f'archived-{mode}']=(ref,dict(ten_round_series_s=sum(meta['round_latency_s'][:args.rounds])))
    result={}
    for arm in data:
        for other in data:
            if arm >= other:
                continue
            left,s1=data[arm]
            right,s2=data[other]
            if len(left)!=args.rounds*10 or len(right)!=len(left):
                raise ValueError(f'Incomplete pair {arm}/{other}')
            bad=[]
            correct=positions=0
            for a,b in zip(left,right,strict=True):
                assert all(a[key]==b[key] for key in ('round','stage','rid','agent','prompt_sha256','prompt_tokens','finish_reason'))
                equal=[x==y for x,y in zip(a['output_ids'],b['output_ids'],strict=True)]
                correct+=sum(equal)
                positions+=len(equal)
                if not all(equal):
                    bad.append(dict(rid=a['rid'],prompt_sha256=a['prompt_sha256'],
                                    output_ids={arm:a['output_ids'],other:b['output_ids']}))
            result[f'{arm}/{other}']=dict(requests=len(left),identical_requests=len(left)-len(bad),
                                         tokens=positions,identical_token_positions=correct,mismatches=bad,
                                         elapsed_s={arm:s1['ten_round_series_s'],other:s2['ten_round_series_s']},
                                         elapsed_ratio=s1['ten_round_series_s']/s2['ten_round_series_s'])
    write_json(here/args.cohort/'comparison.json',result)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--profile',default='fig4-4096-32-b1')
    parser.add_argument('--cohort',required=True)
    parser.add_argument('--rounds',type=int,choices=range(1,11),required=True)
    parser.add_argument('--tokens',type=int,default=10240)
    parser.add_argument('--host-gb',type=int,default=8)
    parser.add_argument('--arm',choices=('kvflow','control','verified','graph-verified'),nargs='+',required=True)
    parser.add_argument('--width',type=int,choices=range(1,65),default=8)
    parser.add_argument('--gate',choices=['hmm','reference','period','adaptive'],default='reference')
    parser.add_argument('--candidate-source',type=Path,help='Additional frozen candidate worktree, requires its full revision')
    parser.add_argument('--candidate-revision',help='Full 40-character Git revision matching candidate-source')
    args=parser.parse_args()
    if (args.candidate_source is None) != (args.candidate_revision is None):
        parser.error('Supply candidate-source and candidate-revision together')
    if args.candidate_source is None:
        args.candidate_source,args.candidate_revision=here/'source',CANDIDATE
    elif not re.fullmatch('[0-9a-f]{40}',args.candidate_revision):
        parser.error('candidate-revision must be the full lowercase commit SHA')
    else:
        args.candidate_source=args.candidate_source.resolve()
    for arm in args.arm:
        run_arm(args,arm)
        compare(args)
