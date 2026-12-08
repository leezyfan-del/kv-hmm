"""Compare equal-capacity arms and locate differing decoded tokens against a larger-host reference."""
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
oracle = root.parent / 'long-host-pressure/token-reference-12gb/01-kvflow'
trials = {a.name: a for a in sorted((root/'long-6gb').glob('*'))}
trials['oracle-12gb'] = oracle
rows = {}
summaries = {}
for name, path in trials.items():
    client = path/'client'
    requests = client/'requests.jsonl'
    if not requests.is_file():
        requests = client/'partial-requests.jsonl'
    rows[name] = [json.loads(s) for s in requests.read_text().splitlines()]
    summaries[name] = {
        'measured_count': len(rows[name]),
        'summary': json.loads((client/'summary.json').read_text()) if (client/'summary.json').exists() else None,
        'cached_token_histogram': Counter(r['cached_tokens'] for r in rows[name]),
        'source_revision': json.loads((path/'policy-source.json').read_text())['commit']
    }
comparisons = {}
for a, b in combinations(trials, 2):
    equal = 0
    differences = []
    matched = total = 0
    for left, right in zip(rows[a], rows[b]):
        assert all(left[k] == right[k] for k in ('rid','workflow_id','stage','agent','prompt_sha256','finish_reason'))
        assert len(left['output_ids']) == len(right['output_ids']) == 32
        offsets = [i for i, (x,y) in enumerate(zip(left['output_ids'],right['output_ids'])) if x != y]
        total += 32
        matched += 32 - len(offsets)
        if offsets:
            differences.append(dict(rid=left['rid'], first_divergence_0based=offsets[0],
                                    token_offsets=offsets,cached_tokens=[left['cached_tokens'],right['cached_tokens']],
                                    output_ids=[left['output_ids'],right['output_ids']]))
        else:
            equal += 1
    comparisons[a+'/'+b] = dict(compared=equal+len(differences),equal=equal,
                                matching_positions=matched,total_positions=total,differences=differences)
config = {}
for name, path in trials.items():
    saved = json.loads((path/'client/server-config.json').read_text())
    config[name] = {k:saved[k] for k in ('model_path','context_length','dtype','random_seed','hicache_size',
                        'max_total_tokens','hicache_io_backend','hicache_mem_layout','hicache_write_policy',
                        'page_size','tp_size','dp_size','max_running_requests','chunked_prefill_size')}
orig = config['01-kvflow']
assert all(c == orig for n,c in config.items() if n != 'oracle-12gb')
assert all(config['oracle-12gb'][k] == v for k,v in orig.items() if k != 'hicache_size')
means = {}
for group in ('kvflow','hmm'):
    group_metrics = [run['summary'] for name,run in summaries.items() if group in name and run['summary'] is not None]
    if group_metrics:
        means[group] = {metric:mean(v[metric] for v in group_metrics) for metric in
                        ('req_s','ttft_p50_ms','ttft_p95_ms','e2e_p50_ms','step_ttft_p50_ms','step_p50_ms',
                         'cached_tokens','steps_with_full_prefix_cached')}
out = dict(cohort='heldout-host-pressure',runs=summaries,pairs=comparisons,config=config,run_means=means)
if len(means) == 2:
    out['req_s_hmm_over_graph'] = means['hmm']['req_s'] / means['kvflow']['req_s']
(root/'long-comparison.json').write_text(json.dumps(out,indent=2)+'\n')
for k, v in comparisons.items():
    print(k, v['equal'], v['compared'], v['matching_positions'], v['total_positions'])
