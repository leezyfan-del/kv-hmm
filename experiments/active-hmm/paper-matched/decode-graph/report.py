"""Check all 100 true prompts and compare each pair without conditioning on output equality."""
import itertools
import json
from pathlib import Path
import re
import statistics

import run


HERE=run.HERE


def read_rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def load_arm(path, prepared):
    rows = read_rows(path/'requests.jsonl')
    assert len(rows) == 100
    for idx, row in enumerate(rows):
        ri, si = divmod(idx, 10)
        expected_role, ids, digest = prepared[ri][si]
        assert row['round'] == ri+1 and row['stage'] == si+1 and row['agent'] == expected_role
        assert row['prompt_sha256'] == digest and row['prompt_tokens'] == len(ids)
        assert len(row['output_ids']) == 32 and row['finish_reason']['type'] == 'length'
    return rows


def parity(a,b):
    differences = []
    equal_ids = 0
    for left,right in zip(a,b,strict=True):
        fields = ('rid','round','stage','agent','prompt_sha256','prompt_tokens','finish_reason')
        assert all(left[k]==right[k] for k in fields)
        equal_ids += sum(x==y for x,y in zip(left['output_ids'],right['output_ids'],strict=True))
        if left['output_ids'] != right['output_ids']:
            differences.append(dict(rid=left['rid'],first_differing_position=next(i for i,(x,y) in
                enumerate(zip(left['output_ids'],right['output_ids'])) if x != y)))
    return dict(equal_prompt_stop_and_order=len(a), exact_sequences=len(a)-len(differences), total_sequences=len(a),
                equal_output_ids=equal_ids, total_output_ids=32*len(a), differences=differences)


def main():
    _, _, _, prepared,_ = run.fig4.load_profile(run.PROFILE)
    design = run.load(HERE/'design.json')
    status = run.load(HERE/'status.json')
    rows = {}
    all_metrics = {}
    reference_checks = {}
    configs = {}
    for i,label in enumerate(design['registered_order'],1):
        path = HERE/f'{i:02d}-{label}'
        if not status.get(label,{}).get('complete'):
            continue
        mode,engine=label.split('-')
        actual = load_arm(path,prepared)
        summary = run.load(path/'summary.json')
        capture = run.load(path/'capture-evidence.json')
        cfg=run.load(path/'server-config.json')
        equal_cfg=['model_path','dtype','quantization','context_length','max_total_tokens','hicache_size',
                   'page_size','tp_size','pp_size','attention_backend','prefill_attention_backend',
                   'decode_attention_backend','max_running_requests','chunked_prefill_size',
                   'enable_holding','load_ahead_step','random_seed','sampling_backend','mem_fraction_static',
                   'hicache_write_policy','disable_prefetch','cuda_graph_max_bs','cuda_graph_bs']
        configs[label]={k:cfg[k] for k in equal_cfg}
        assert cfg['disable_cuda_graph'] == (engine=='eager') and bool(cfg.get('hmm_cache_model'))==(mode=='hmm')
        assert all(v == configs[label] for v in configs.values())
        earlier = load_arm(run.REFERENCE/run.REF_ARMS[mode],prepared)
        reference_checks[label] = parity(actual,earlier)
        rows[label] = actual
        logs=(path/'server.log').read_text(errors='replace')
        capture_info=[ln for ln in logs.splitlines() if 'Capture cuda graph end.' in ln]
        timing = summary['round_latency_s']
        all_metrics[label] = dict(mean_workflow_s=statistics.mean(timing),within_process_workflow_sample_sd_s=statistics.stdev(timing),
                                   total_workflow_s=sum(timing),round_latency_s=timing,request_s=100/sum(timing),
                                   output_token_s=3200/sum(timing),sum_graph_http_s=sum(r['graph_s'] for r in actual) if mode=='kvflow' else 0,
                                   cached_tokens=sum(r['cached_tokens'] for r in actual),generate_http_sum_s=sum(r['generate_s'] for r in actual),
                                   seconds_to_ready=summary['seconds_to_ready'],capture_evidence=capture,capture_done_log=capture_info)
    checks = {f'{a}_vs_{b}':parity(rows[a],rows[b]) for a,b in itertools.combinations(rows,2)}
    measures = {}
    for key,a,b in [('cuda_over_eager_original','kvflow-eager','kvflow-b1'),
                    ('cuda_over_eager_hmm','hmm-eager','hmm-b1'),
                    ('hmm_over_original_after_common_cuda','kvflow-b1','hmm-b1'),
                    ('hmm_over_original_eager','kvflow-eager','hmm-eager')]:
        if a in rows and b in rows:
            measures[key] = dict(denominator_policy=a, numerator_policy=b,
                                 speedup=all_metrics[a]['total_workflow_s']/all_metrics[b]['total_workflow_s'],
                                 parity=parity(rows[a],rows[b]))
    report = dict(design_sha256=run.sha(HERE/'design.json'),status=status,modes=all_metrics,
                  common_config=next(iter(configs.values()),{}),all_input_hashes_stops_checked=True,
                  paired=measures,all_six_cross_mode_comparisons=checks,historical_reference_checks=reference_checks)
    run.fig4.write_json(HERE/'comparison.json',report)
    return report


if __name__=='__main__':
    main()
