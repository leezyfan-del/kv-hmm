"""Isolate prefix construction history on pristine KVFlow, with no cross-role prefix overlap."""
import json
from functools import partial
import requests
from unittest.mock import patch
from types import SimpleNamespace

from probe import here, project, runner, workflows, agents, write_json

def execute(args, layout):
    args.out.mkdir()
    evidence = []
    with requests.Session() as session:
        session.trust_env = False
        reply=session.get(args.url+'/get_server_info',timeout=60); reply.raise_for_status()
        write_json(args.out/'server-config.json', reply.json())
        first_ids=set()
        for (instance,step), boundaries in layout:
            wid,seq = workflows[instance]
            _,agent,ids=seq[step]
            assert ids[0] not in first_ids
            first_ids.add(ids[0])
            rid=f'{wid}-{step}'
            logits=set()
            for trial in [here.parent/'abba/01-kvflow',here.parent/'abba/02-hmm',here/'graph-2gb/01-kvflow']:
                data = [json.loads(l) for l in (trial/'client/requests.jsonl').read_text().splitlines()]
                logits.update(next(r for r in data if r['rid']==rid)['output_ids'])
            warm_results=[]
            for length in boundaries:
                q=session.post(args.url+'/generate',json=dict(input_ids=agents[agent][:length], agent_id=agent,
                    sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True)),timeout=120)
                q.raise_for_status()
                meta=q.json()['meta_info'];warm_results.append(dict(prompt_tokens=length,cached_tokens=meta['cached_tokens']))
            payload=dict(input_ids=ids,agent_id=agent,rid=f'prefix-layout-{rid}',return_logprob=True,
                         top_logprobs_num=5,logprob_start_len=-1,token_ids_logprob=sorted(logits),
                         sampling_params=dict(temperature=0,max_new_tokens=8,ignore_eos=True))
            q=session.post(args.url+'/generate',json=payload,timeout=120);q.raise_for_status()
            res=q.json();meta=res['meta_info']
            assert meta['cached_tokens']==(512 if boundaries else 0)
            evidence.append(dict(rid=rid,warm_boundaries=boundaries,warmup=warm_results,
                                 cached_tokens=meta['cached_tokens'], output_ids=res['output_ids'],
                                 output_token_ids_logprobs=meta['output_token_ids_logprobs'],
                                 output_top_logprobs=meta['output_top_logprobs']))
            write_json(args.out/'observations.json',evidence)

if __name__=='__main__':
    settings=SimpleNamespace(profile='branch',cohort='host-pressure',instances=3,instance_offset=0,
              candidate_source=project/'source/KVFlow',baseline_source=project/'runtime/kvflow-ab-baseline',
              device='0',tokens=3072,host_gib=2,log_level='info',audit=False,audit_waits=False,
              model=None,markov_model=None,uniform_model=None,candidate_flag=[])
    layouts = [('split-half',[((4,0),[]),((3,1),[256,512,512]),((7,5),[256,512,512])]),
               ('split-last',[((4,0),[512,512]),((3,1),[511,512,512]),((7,5),[511,512,512])])]
    for tag,layout in layouts:
        with patch.object(runner,'replay',partial(execute,layout=layout)):
            runner.serve_one(settings,'kvflow-no-graph',here/tag)
