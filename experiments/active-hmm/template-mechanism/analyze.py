"""Verify the counterfactual controls and summarize paired policy ratios on the confirmation trace."""
import json
import sys
from pathlib import Path

run = Path(__file__).resolve().parent
conditions = json.loads((run/'conditions.json').read_text())
summary = json.loads((run/'comparison.json').read_text())
paths = sorted((run/'trials').glob('0*'))
def rows(path):
    return [json.loads(line) for line in (path/'client/requests.jsonl').read_text().splitlines()]
golden = rows(run.parent/'template-abba/01-kvflow')
def identity(r):
    return (r['rid'], r['agent'], r['workflow_id'], r['stage'], r['prompt_sha256'], r['output_ids'],r['finish_reason'])
rounds = []
for path in paths:
    observed = rows(path)
    assert [identity(r) for r in observed] == [identity(r) for r in golden]
    source = json.loads((path/'policy-source.json').read_text())
    conf = json.loads((path/'client/server-config.json').read_text())
    data = json.loads((path/'client/summary.json').read_text())
    arm = source['arm']
    assert data['cohort'] == 'confirmation' and data['instances'] == 8 and not data['graph']
    if arm in ('uniform', 'hmm'):
        assert source['commit'] == conditions['source_commit']
        assert source['model_sha256'] == conditions['model_sha256'][arm]
        assert conf['hmm_cache_prefix_lookahead'] and conf['hmm_cache_confidence'] == .6
        assert not conf['hmm_cache_keep_tails']
    rounds.append(dict(arm=arm,req_s=data['req_s'],step_ttft_p50_ms=data['step_ttft_p50_ms'],
                       step_ttft_p95_ms=data['step_ttft_p95_ms'],step_p95_ms=data['step_p95_ms'],
                       cached_tokens=data['cached_tokens']))
assert [r['arm'] for r in rounds] == ['kvflow-no-graph','uniform','hmm','hmm','uniform','kvflow-no-graph']
m = summary['median_of_run_metrics']
result = dict(models=conditions['model_sha256'],cohort='confirmation',instances=8,unique_requests=80,
              output_tokens_compared_per_run=sum(len(r['output_ids']) for r in golden),
              all_six_match_original_confirmation_outputs=True,rounds=rounds,medians=m,
              hmm_over_uniform_req_s=m['hmm']['req_s']/m['uniform']['req_s'],
              uniform_over_graph_free_original_req_s=m['uniform']['req_s']/m['kvflow-no-graph']['req_s'],
              hmm_over_graph_free_original_req_s=m['hmm']['req_s']/m['kvflow-no-graph']['req_s'],
              paired_hmm_over_uniform_req_s=[rounds[2]['req_s']/rounds[1]['req_s'],
                                             rounds[3]['req_s']/rounds[4]['req_s']])
sys.path.insert(0,str(run.parents[2]/'runtime/kvflow-hmm-template/python/sglang/srt'))
from hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner
result['offline_forecast_replay'] = {}
for name,path in [('uniform',run/'uniform.json'),('markov',run.parent/'active-markov.json'),
                  ('hmm',run.parent/'active-agent.json')]:
    planner = AgentReusePlanner(AgentDistanceHMM.load(path), confidence=.6)
    confident = two_candidates = 0
    for row in golden:
        decision = planner.observe(row['workflow_id'],row['agent'])
        probs = sorted(decision.next_probabilities.values(), reverse=True)
        confident += not decision.abstained
        two_candidates += probs[0] + probs[1] >= .85 and probs[1] >= .08
    result['offline_forecast_replay'][name] = dict(events=len(golden),confident=confident,
                                                  passed_two_candidate_threshold=two_candidates)
assert result['offline_forecast_replay']['uniform']['confident'] == 0
assert result['offline_forecast_replay']['uniform']['passed_two_candidate_threshold'] == 0
(run/'mechanism-analysis.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if 'req_s' in k})
