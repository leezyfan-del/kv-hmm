"""Join admission-time active prefix forecasts to subsequent observations from real requests."""
import hashlib
import json
import sys
from array import array
from collections import defaultdict
from pathlib import Path
import numpy as np

run = Path(__file__).resolve().parent
project = run.parents[2]
sys.path.insert(0, str(project/'source/KVFlow/python/sglang/srt'))
from hmm_shadow.agent_policy import AgentDistanceHMM
sys.path.insert(0, str(project/'scripts'))
from bench_active_hmm import make_workload

arm = run/'01-hmm'
config = json.loads((arm/'client/server-config.json').read_text())
model_file = Path(config['hmm_cache_model'])
policy_sha = hashlib.sha256(model_file.read_bytes()).hexdigest()
assert policy_sha == json.loads((arm/'policy-source.json').read_text())['model_sha256']
model = AgentDistanceHMM.load(model_file)
next_role = model.first_hit_tables(1)[0]
agents,stages,workflows = make_workload('branch','active-shadow-inspection',2)
namespace = (config['model_path'], config['revision'], None)
prefix_ids = {}
for role,tokens in agents.items():
    a = array('q', tokens)
    if sys.byteorder != 'little':
        a.byteswap()
    prefix_ids[role] = hashlib.blake2b(json.dumps(namespace).encode()+b'\x00'+a.tobytes(),digest_size=16).hexdigest()
rows = [json.loads(l) for l in (arm/'shadow.jsonl').read_text().splitlines()]
client = {r['rid']: r for l in (arm/'client/requests.jsonl').read_text().splitlines() if (r:=json.loads(l))}
by_workflow = defaultdict(list)
for row in rows:
    assert row['rid'] in client and row['agent_id'] == client[row['rid']]['agent']
    by_workflow[row['workflow_id']].append(row)
max_error = 0.
maps = full = correct_role = correct_prefix = correct_node = ranked_match = forecasts = 0
links = []
for wid,seq in by_workflow.items():
    assert [r['step'] for r in seq] == list(range(1,len(seq)+1))
    posterior = None
    for i,row in enumerate(seq):
        role = row['agent_id']
        snap = row['active_prediction']
        posterior = model.update(posterior,role)
        local = posterior.reshape(len(model.agents),model.clones)[model.agents.index(role)]
        dist = posterior @ next_role
        max_error = max(max_error, float(np.max(np.abs(local - np.array(snap['clone_posterior'])))),
                        float(np.max(np.abs(dist - np.array([snap['next_agents'][r] for r in model.agents])))))
        assert abs(sum(snap['next_agents'].values()) - 1) < 1e-12
        top = snap['top_targets']
        assert [t['agent'] for t in top] == sorted(snap['next_agents'],key=snap['next_agents'].get,reverse=True)[:2]
        for t in top:
            assert t['template'] == prefix_ids[t['agent']]
            assert t['template_tokens'] == len(agents[t['agent']]) == 512
            assert 0 <= t['mapped_tokens'] <= 512
            assert t['probability'] == snap['next_agents'][t['agent']]
            maps += t['node_id'] is not None
            full += t['mapped_tokens'] == 512
        if i + 1 == len(seq): continue
        nxt = seq[i+1]
        assert row['recorded_at'] <= nxt['arrived_at']
        best = top[0]
        role_hit = best['agent'] == nxt['agent_id']
        prefix_hit = best['template'] == nxt['prefix']
        node_hit = best['node_id'] == nxt['node_id'] and best['node_id'] is not None
        correct_role += role_hit
        correct_prefix += prefix_hit
        correct_node += node_hit
        ranked_match += any(t['agent']==nxt['agent_id'] and t['template']==nxt['prefix'] and
                            t['node_id']==nxt['node_id'] for t in top)
        forecasts += 1
        links.append(dict(workflow_id=wid,from_rid=row['rid'],next_rid=nxt['rid'],
                          posterior=snap['clone_posterior'],forecast=best,actual_agent=nxt['agent_id'],
                          actual_prefix=nxt['prefix'],actual_node_id=nxt['node_id'],
                          actual_matched_tokens=nxt['matched_tokens'],exact_prefix_hit=prefix_hit))
assert len(rows) == 20 and len(client)==20 and forecasts == 18 and max_error < 1e-12
report = dict(policy_model_sha256=policy_sha,workflows=len(by_workflow),requests=len(rows),
              active_forecasts_checked=len(rows),future_requests=forecasts,posterior_and_probability_max_abs_error=max_error,
              top2_templates_fingerprinted=2*len(rows),top2_targets_with_node_id=maps,top2_fully_mapped=full,
              next_top1_role_hits=correct_role,next_top1_fingerprint_hits=correct_prefix,next_top1_node_id_hits=correct_node,
              next_top2_role_fingerprint_and_node_hits=ranked_match,joins=links)
(run/'verified.json').write_text(json.dumps(report,indent=2)+'\n')
print({k:v for k,v in report.items() if k!='joins'})
