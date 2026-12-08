"""Replay the GPU1 sentinel warmup and compare to prefix-only on the same GPU0 executable."""
import json
import hashlib
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace
import requests
from probe import runner, here, project, workflows, agents, write_json

def examine(args):
    args.out.mkdir()
    findings=[]
    with requests.Session() as s:
        s.trust_env=False
        config=s.get(args.url+'/get_server_info',timeout=60);config.raise_for_status()
        write_json(args.out/'server-config.json',config.json())
        # Ensure the pristine tokenizer worker handles before the first flush.
        bootstrap=s.post(args.url+'/generate',json=dict(input_ids=[31999,31999],sampling_params=dict(max_new_tokens=1)),timeout=60)
        bootstrap.raise_for_status()
        for instance,step in [(3,1),(7,5),(4,0)]:
            wid,seq=workflows[instance];_,agent,ids=seq[step];rid=f'{wid}-{step}'
            for mode in ('gpu1-sentinel','prefix-only','gpu1-sentinel-scores'):
                flushed=s.post(args.url+'/flush_cache',timeout=30);flushed.raise_for_status()
                lengths=[]
                primes = [agents[agent],agents[agent]] if mode=='prefix-only' else [agents[agent]+[120001]]
                for prefix in primes:
                    resp=s.post(args.url+'/generate',json=dict(input_ids=prefix,agent_id=agent,
                        sampling_params=dict(max_new_tokens=1,temperature=0,ignore_eos=True)),timeout=60)
                    resp.raise_for_status()
                    lengths.append(resp.json()['meta_info']['cached_tokens'])
                payload=dict(input_ids=ids,agent_id=agent,sampling_params=dict(max_new_tokens=8,temperature=0,ignore_eos=True))
                if mode.endswith('scores'):
                    payload.update(return_logprob=True,top_logprobs_num=5,logprob_start_len=-1)
                res=s.post(args.url+'/generate',json=payload,timeout=90);res.raise_for_status()
                data=res.json()
                assert data['meta_info']['cached_tokens']==512
                findings.append(dict(rid=rid,actual_http_rid=data['meta_info']['id'],agent_id=agent,mode=mode,
                                input_sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),warmup_cached_tokens=lengths,
                                cached_tokens=512,output_ids=data['output_ids'],
                                top_logprobs=data['meta_info'].get('output_top_logprobs')))
                write_json(args.out/'observations.json',findings)

if __name__=='__main__':
    cfg=SimpleNamespace(profile='branch',cohort='host-pressure',instances=3,instance_offset=0,
        device='0',tokens=3072,host_gib=2,log_level='info',audit=False,audit_waits=False,
        model=None,markov_model=None,uniform_model=None,candidate_flag=[],
        candidate_source=project/'source/KVFlow',baseline_source=project/'runtime/kvflow-ab-baseline')
    with patch.object(runner,'replay',examine):
        runner.serve_one(cfg,'kvflow-no-graph',here/'gpu1-protocol-on-gpu0')
