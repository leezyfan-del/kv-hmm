"""Use the unchanged Fig. 7 concurrent client, varying only symmetric launch settings."""
import argparse
import importlib.util
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace

HERE=Path(__file__).resolve().parent
FIG7=HERE.parent/'fig7'
ROOT=HERE.parents[3]
sys.path.insert(0,str(FIG7))
from replay import client,load,run_group
from report import report
s=importlib.util.spec_from_file_location('fig7_serving',FIG7/'run.py')
serving=importlib.util.module_from_spec(s);s.loader.exec_module(serving)
PROFILES={
    'bf16-default': ([], {}),
    'fp16-default': (['--dtype','float16'], {}),
    'fp16-static': (['--dtype','float16','--decode-attention-backend','triton',
                     '--triton-attention-num-kv-splits','1','--triton-attention-reduce-in-fp32'],
                    {'SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS':'true'}),
    'bf16-static': (['--decode-attention-backend','triton','--triton-attention-num-kv-splits','1',
                     '--triton-attention-reduce-in-fp32'],{'SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS':'true'})
}

for dtype in ("fp16","bf16"):
    base_flags,static_env=PROFILES[f"{dtype}-static"]
    PROFILES[f"{dtype}-static-warm"]=(base_flags,static_env)
    PROFILES[f"{dtype}-pages64-warm"]=([*base_flags,"--page-size","64"],static_env)

def warm_templates(url, out):
    train=ROOT/'experiments/active-hmm/peer/train/client/requests.jsonl'
    manifest,_=load()
    assert hashlib.sha256(train.read_bytes()).hexdigest()==manifest['role_training_log_sha256']
    rows=[json.loads(l) for l in train.read_text().splitlines()]
    assert sorted({r['finqa_line'] for r in rows})==list(range(1,9))
    tokens={}
    for role in ('planning','executing','expressing','reviewing'):
        prompts=[r['input_ids'] for r in rows if r['agent']==role]
        tokens[role]=os.path.commonprefix(prompts)
    with client() as http:
        for i,(role,ids) in enumerate(tokens.items()):
            # The non-role handle prevents feeding HMM observations or declaring
            # a template. The real role prefix is backed by the same radix cache.
            inp=ids+[120010+i]
            r=http.post(url+'/generate',json=dict(rid=f'parity-warm-{i}',agent_id='bootstrap',
                 input_ids=inp,sampling_params=dict(max_new_tokens=1,temperature=0,ignore_eos=True)),timeout=60)
            r.raise_for_status()
            assert r.json()['meta_info']['prompt_tokens']==len(inp)
    serving.write(out/'warmup.json',dict(train_sha256=manifest['role_training_log_sha256'],
                  role_prefix_lengths={k:len(v) for k,v in tokens.items()},tokens=tokens))

class Launcher:
    def __init__(self,flags,extra):
        self.flags,self.extra=flags,extra
    def __getattr__(self,name):
        return getattr(subprocess,name)
    def Popen(self,cmd,**kwargs):
        return subprocess.Popen([*cmd,*self.flags],**{**kwargs,'env':{**kwargs['env'],**self.extra}})

def trial(args,profile,arm,n):
    manifest,groups=load()
    flags,env=PROFILES[profile]
    serving.subprocess=Launcher(flags,env)
    out=HERE/'runs'/profile/f'{n:02}-{arm}'
    out.mkdir(parents=True,exist_ok=False)
    serving.write(out/'spec.json',dict(arm=arm,device=args.device,profile=profile,flags=flags,env=env,runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            protocol='16 independent closed-loop lanes on immutable recorded downstream inputs', trace=manifest['measured_16_sha256']))
    with serving.service(args,arm,out,manifest) as url:
        if profile.endswith('-warm'):
            warm_templates(url,out)
        result,rows=run_group(url,arm)
        (out/'requests.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    log=(out/'server.log').read_text(errors='replace')
    assert not any(x in log for x in ('Traceback (most recent call last)','Prefill out of memory','[Prefetch] Exception'))
    result['logged_max_prefill_batch']=max([0,*map(int,re.findall(r'Prefill batch\. #new-seq: (\d+)',log))])
    result['logged_max_decode_batch']=max([0,*map(int,re.findall(r'Decode batch\. #running-req: (\d+)',log))])
    serving.write(out/'summary.json',result)
    assert result['peak_client_inflight']==16
    rep=report(out.parent)
    serving.write(out.parent/'report.json',rep)
    print(profile,arm,result['group_makespan_s'],result['logged_max_decode_batch'],
          {k:v['exact_sequences_and_stops'] for k,v in rep['token_and_stop_checks'].items() if 'archived' not in k},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--profile',nargs='+',choices=PROFILES,required=True)
    p.add_argument('--order',nargs='+',choices=['kvflow','hmm','gpu','hicache'],default=['kvflow','hmm'])
    p.add_argument('--start',type=int,default=1)
    p.add_argument('--device',default='1')
    p.add_argument('--baseline',type=Path,default=ROOT/'runtime/kvflow-ab-baseline')
    p.add_argument('--candidate',type=Path,default=ROOT/'runtime/kvflow-hmm-confirmed')
    a=p.parse_args()
    for prof in a.profile:
        for n,arm in enumerate(a.order,a.start):
            trial(a,prof,arm,n)
