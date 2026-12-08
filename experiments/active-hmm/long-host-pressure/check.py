"""Report the capacity-matched failures and compare outputs to the larger-host original reference."""
import json
from collections import Counter
from pathlib import Path

run = Path(__file__).resolve().parent
candidate = run / 'trials/02-hmm/client'
reference = run / 'token-reference-12gb/01-kvflow/client'

def load(path):
    return [json.loads(s) for s in path.read_text().splitlines()]

observed = load(candidate / 'requests.jsonl')
expected = load(reference / 'requests.jsonl')
assert len(observed) == len(expected) == 80
failures = []
for arm in ('trials/01-kvflow','retry-6gb/01-kvflow'):
    root = run / arm
    completed = load(root/'client/partial-requests.jsonl')
    log = (root/'server.log').read_text()
    assert 'Prefill out of memory' in log and 'Try to allocate 1024 tokens.' in log
    failures.append(dict(path=arm, measured_requests_completed=len(completed), failed_rid=observed[len(completed)]['rid'],
                         reason='Prefill KV slot allocation failed; tree diagnostics then raised AttributeError'))
differences = []
matching_tokens = 0
for a,b in zip(observed, expected, strict=True):
    assert (a['rid'],a['prompt_sha256'],a['agent'],a['stage']) == (b['rid'],b['prompt_sha256'],b['agent'],b['stage'])
    assert a['finish_reason'] == b['finish_reason'] and len(a['output_ids']) == len(b['output_ids']) == 32
    offsets = [i for i,(left,right) in enumerate(zip(a['output_ids'],b['output_ids'])) if left != right]
    matching_tokens += 32-len(offsets)
    if offsets:
        differences.append(dict(rid=a['rid'],first_divergence=offsets[0],differing_positions=offsets,
                                candidate_cached_tokens=a['cached_tokens'],reference_cached_tokens=b['cached_tokens'],
                                candidate_output_ids=a['output_ids'],reference_output_ids=b['output_ids']))
report = dict(hicache_size_flag=6,host_tokens=45776,device_kv_tokens=12288,
              same_budget_original_failures=failures, same_budget_ratio=None,
              candidate=json.loads((candidate/'summary.json').read_text()),
              candidate_hit_histogram=Counter(row['cached_tokens'] for row in observed),
              reference_hicache_size_flag=12,
              reference_role='Output identity check only, given a larger original host KV pool',
              prompts_and_finish_reasons_equal=True, reference_requests=len(expected),
              equal_outputs=len(expected)-len(differences), matching_token_positions=matching_tokens,
              total_output_tokens=len(expected)*32, output_differences=differences)
(run/'pressure-result.json').write_text(json.dumps(report,indent=2)+'\n')
print('same output requests',report['equal_outputs'],'matching positions',matching_tokens,'of',len(expected)*32)
