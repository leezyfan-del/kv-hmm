"""Compare 6 GiB host-lookahead trials to repair-matched controls and to oracle IDs."""
import json
from collections import Counter
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
arms = {"oracle-12gb": root.parent.parent/'long-host-pressure/token-reference-12gb/01-kvflow'}
arms.update({a.name: a for a in sorted((root.parent/'long-6gb').glob('[0-9]*'))})
arms.update({f'new/{a.name}': a for a in sorted((root/'trials').glob('[0-9]*'))})
out = {}
records = {}
configs = {}
shared_keys = ('model_path', 'context_length', 'max_total_tokens', 'hicache_size', 'dtype',
               'hicache_io_backend', 'hicache_write_policy', 'hicache_mem_layout', 'page_size',
               'random_seed', 'max_running_requests', 'chunked_prefill_size', 'tp_size', 'dp_size')
for name, path in arms.items():
    client = path/'client'
    if not (client/'server-config.json').exists():
        continue
    cfg = json.loads((client/'server-config.json').read_text())
    configs[name] = {k: cfg[k] for k in shared_keys}
    if name.startswith('new/') and name.endswith(('-on','-off')):
        assert cfg['hmm_cache_host_lookahead'] is name.endswith('-on')
        assert cfg['hmm_cache_prefix_lookahead'] and cfg['hmm_cache_model']
        assert cfg['hmm_cache_batch_wait_ms'] == 0 and not cfg['hicache_bulk_load']
    rows = client/'requests.jsonl'
    if not rows.exists():
        rows = client/'partial-requests.jsonl'
    if not rows.exists():
        continue
    d = [json.loads(s) for s in rows.read_text().splitlines()]
    records[name] = d
    summary = client/'summary.json'
    out[name] = dict(summary=json.loads(summary.read_text()) if summary.exists() else None,
                     histogram=Counter(r['cached_tokens'] for r in d), row_count=len(d),
                     revision=json.loads((path/'policy-source.json').read_text())['commit'])
    after = client/'server-config-after.json'
    if after.exists():
        counters = json.loads(after.read_text())['internal_states']
        out[name]['post_workload_hmm_cache_stats'] = [state['hmm_cache_stats'] for state in counters]
    keys = ('rid','workflow_id','agent','stage','prompt_sha256','finish_reason')
    baseline = records['oracle-12gb']
    pairs = list(zip(d, baseline))
    assert all(all(a[k] == b[k] for k in keys) for a,b in pairs)
    diffs = [dict(rid=a['rid'],cached=[a['cached_tokens'],b['cached_tokens']],
                  output_ids=[a['output_ids'],b['output_ids']]) for a,b in pairs if a['output_ids'] != b['output_ids']]
    out[name].update(matches_oracle=len(pairs)-len(diffs),diffs=diffs)
for name, config in configs.items():
    if name != 'oracle-12gb':
        assert config == configs['01-kvflow']
groups = {
    'repaired_graph': [v for k,v in out.items() if k.endswith('kvflow') and '/' not in k],
    'repaired_hmm': [v for k,v in out.items() if k.endswith('hmm') and '/' not in k],
    'same_source_policy_off': [v for k,v in out.items() if k.startswith('new/') and k.endswith('-off')],
    'new_host_lookahead': [v for k,v in out.items() if k.startswith('new/') and 'hmm' in k
                           and '-off' not in k],
}
metrics = ('req_s','ttft_p50_ms','ttft_p95_ms','step_ttft_p50_ms','e2e_p50_ms','step_p50_ms',
           'cached_tokens','steps_with_full_prefix_cached')
means = {k:{m:mean(v['summary'][m] for v in vals) for m in metrics} for k,vals in groups.items()
         if vals and all(v['summary'] for v in vals)}
paired = {}
for on, off in (('new/01-hmm-on','new/02-hmm-off'),('new/04-hmm-on','new/03-hmm-off')):
    if on not in records or off not in records:
        continue
    changes = Counter()
    for used, control in zip(records[on], records[off], strict=True):
        assert used['rid'] == control['rid'] and used['prompt_sha256'] == control['prompt_sha256']
        changes[f"{control['cached_tokens']} to {used['cached_tokens']}"] += 1
    paired[f"{on} / {off}"] = dict(cache_changes=changes,
                             req_s_ratio=out[on]['summary']['req_s']/out[off]['summary']['req_s'],
                             p95_ttft_ratio=out[off]['summary']['ttft_p95_ms']/out[on]['summary']['ttft_p95_ms'])
report = dict(runs=out, config=configs, run_means=means, paired=paired)
(root/'comparison.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(means,indent=2))
