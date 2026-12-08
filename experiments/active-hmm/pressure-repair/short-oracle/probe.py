"""Compare independent cold and prefix-only original KVFlow generation for two mismatches."""
import hashlib
import json
import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import requests

here = Path(__file__).resolve().parent
project = here.parents[3]
sys.path.insert(0, str(project/'scripts'))
from bench_active_hmm import make_workload, write_json
import run_active_hmm as runner

agents, _, workflows = make_workload('branch','host-pressure',8)
cases = []
for instance, step in [(3,1),(7,5)]:
    wid,steps = workflows[instance]
    stage,agent,ids = steps[step]
    rid = f'{wid}-{step}'
    observations = {}
    for arm in ('01-kvflow','02-hmm','03-hmm','04-kvflow'):
        rows = [json.loads(l) for l in (here.parent/'abba'/arm/'client/requests.jsonl').read_text().splitlines()]
        row = next(r for r in rows if r['rid']==rid)
        assert row['agent'] == agent and row['prompt_sha256']==hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        observations[arm] = row['output_ids']
    assert observations['01-kvflow'] == observations['04-kvflow'] != observations['02-hmm'] == observations['03-hmm']
    cases.append((rid,agent,ids,observations))
assert cases[0][2][0] != cases[1][2][0]

def run_probes(args, warm_case, with_scores):
    args.out.mkdir()
    evidence = []
    with requests.Session() as client:
        client.trust_env = False
        config = client.get(args.url+'/get_server_info',timeout=60)
        config.raise_for_status()
        write_json(args.out/'server-config.json',config.json())
        for i,(rid,agent,ids,trials) in enumerate(cases):
            warm = i == warm_case
            if warm:
                # Match the reproduction's two prefix-only requests. This fresh
                # server has no other prompts sharing even the first target token.
                for _ in range(2):
                    wr = client.post(args.url+'/generate', json=dict(
                        input_ids=agents[agent], agent_id=agent,
                        sampling_params=dict(temperature=0,max_new_tokens=1,ignore_eos=True)),timeout=120)
                    wr.raise_for_status()
                    assert len(wr.json()['output_ids']) == 1
            params = dict(input_ids=ids,agent_id=agent,rid=f'{rid}-isolated',workflow_id=f'{rid}-check',
                          sampling_params=dict(temperature=0,max_new_tokens=8,ignore_eos=True))
            if with_scores:
                tokens = sorted(set(trials['01-kvflow'] + trials['02-hmm']))
                params.update(return_logprob=True,top_logprobs_num=5,logprob_start_len=-1,
                              token_ids_logprob=tokens)
            reply = client.post(args.url+'/generate',json=params,timeout=120)
            reply.raise_for_status()
            result = reply.json()
            assert 'error' not in result, result
            meta = result['meta_info']
            assert meta['cached_tokens'] == (512 if warm else 0),meta['cached_tokens']
            assert len(result['output_ids']) == meta['completion_tokens'] == 8
            evidence.append(dict(rid=rid,warm=warm,agent=agent,cached_tokens=meta['cached_tokens'],
                                 output_ids=result['output_ids'],finish_reason=meta['finish_reason'],
                                 output_token_logprobs=meta.get('output_token_logprobs'),
                                 output_top_logprobs=meta.get('output_top_logprobs'),
                                 output_token_ids_logprobs=meta.get('output_token_ids_logprobs')))
            write_json(args.out/'observations.json',evidence)
if __name__ == '__main__':
    args=SimpleNamespace(profile='branch', cohort='host-pressure', instances=2, instance_offset=0,
                         candidate_source=project/'source/KVFlow', baseline_source=project/'runtime/kvflow-ab-baseline',
                         device='0', tokens=3072, host_gib=2, log_level='info', audit=False, audit_waits=False,
                         model=None, markov_model=None, uniform_model=None, candidate_flag=[])
    for case in (1,0):
        folder = here / f'fresh-warm-case-{case}'
        with patch.object(runner,'replay',partial(run_probes,warm_case=case,with_scores=True)):
            runner.serve_one(args,'kvflow-no-graph',folder)
