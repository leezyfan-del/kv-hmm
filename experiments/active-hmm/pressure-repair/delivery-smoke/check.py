"""Check the delivered frozen configuration against the independent 12 GiB token oracle."""
import json
from collections import Counter
from pathlib import Path

run = Path(__file__).resolve().parent
folder = run/'01-hmm'
oracle = run.parent.parent/'long-host-pressure/token-reference-12gb/01-kvflow'
def read(folder):
    return [json.loads(s) for s in (folder/'client/requests.jsonl').read_text().splitlines()]
replica = read(oracle)
rows = read(folder)
diffs = []
assert len(replica) == len(rows) == 80
for r, ref in zip(rows, replica):
    assert all(r[k] == ref[k] for k in ('rid','workflow_id','agent','stage','prompt_sha256','finish_reason'))
    assert len(r['output_ids']) == len(ref['output_ids']) == 32
    if r['output_ids'] != ref['output_ids']:
        diffs.append(dict(rid=r['rid'], actual=r['output_ids'], reference=ref['output_ids'],
                          cached=[r['cached_tokens'],ref['cached_tokens']]))
cfg = json.loads((folder/'client/server-config-after.json').read_text())
baseline_cfg = json.loads((run.parent/'host-lookahead/trials/01-hmm-on/client/server-config-after.json').read_text())
keys = ('model_path','context_length','max_total_tokens','hicache_size','dtype','hicache_io_backend',
        'hicache_write_policy','hicache_mem_layout','page_size','random_seed','max_running_requests',
        'chunked_prefill_size','hmm_cache_prefix_lookahead','hmm_cache_host_lookahead','tp_size','dp_size')
assert all(cfg[k] == baseline_cfg[k] for k in keys)
report = dict(source=json.loads((folder/'policy-source.json').read_text()), cfg={k:cfg[k] for k in keys},
              confirmation_runs=1, measured_count=len(rows), matches_oracle=len(rows)-len(diffs),
              diffs=diffs, matching_token_positions=sum(x==y for r,ref in zip(rows,replica)
                                for x,y in zip(r['output_ids'],ref['output_ids'])),
              cache_histogram=Counter(r['cached_tokens'] for r in rows),
              final_stats=cfg['internal_states'][0]['hmm_cache_stats'],
              summary=json.loads((folder/'client/summary.json').read_text()))
(run/'check.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
