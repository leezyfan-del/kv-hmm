"""Report Qwen PP3 measured rounds, exact replay and rank-reported acceptance stats."""
import argparse
import json
from pathlib import Path
import statistics
import re

HERE=Path(__file__).resolve().parent


def read(folder,name):
    return json.loads((folder/name).read_text())


def report(folder):
    verified=read(folder/'verified','summary.json')
    comparison=read(folder,'comparison.json')
    rounds=verified['rounds']
    log=(folder/'verified/server.log').read_text(errors='replace')
    prefills={rank:re.findall(rf"PP{rank}\] INFO Prefill batch. #new-seq: (\d+), #new-token: (\d+), #cached-token: (\d+)",log)
              for rank in range(3)}
    decodes={rank:re.findall(rf"PP{rank}\] INFO Decode batch. #running-req: (\d+)",log) for rank in range(3)}
    sync=dict(prefill_batches_by_stage=[len(prefills[i]) for i in range(3)],
              prefill_shapes_ordered_equal=prefills[0]==prefills[1]==prefills[2],
              periodic_decode_logs_by_stage=[len(decodes[i]) for i in range(3)],
              periodic_decode_batch_sizes_equal=decodes[0]==decodes[1]==decodes[2],
              layout_mismatch_count=log.count("PP HMM layout mismatch"),
              rank_counters_returned=len(verified['verification_stats_as_reported']))
    assert all(sync['prefill_batches_by_stage']) and sync['prefill_shapes_ordered_equal']
    assert sync['layout_mismatch_count']==0 and sync['periodic_decode_batch_sizes_equal']
    spec=read(folder/'verified','spec.json')
    has_gpu_archive=(spec['profile']['profile']=='fig4-4096-32-b1' and
                     spec['gpu_token_budget_per_stage']==10240 and spec['host_decimal_gb_per_stage']==8)
    gpu=read(HERE.parent/'pp3/series-10240/gpu','summary.json')['round_latency_s'][:rounds] if has_gpu_archive else []
    candidate=verified['round_latency_s']
    result=dict(rounds=rounds,requests=verified['requests'],tokens=verified['generated_tokens'],
        verified_s=candidate,historical_gpu_only_s=gpu,
        gpu_only_s_over_verified_s=sum(gpu)/sum(candidate) if gpu else None,comparisons=comparison,
        verified_extra=verified['committed_extra_tokens'],multirow=verified['executed_multirow'],
        stage_counters=verified['verification_stats_as_reported'],pipeline_log_checks=sync,valid_for_comparison=False)
    if 'archived-gpu/verified' in comparison:
        archive=HERE.parent/'pp3/series-10240/gpu'
        other_spec=read(archive,'spec.json')
        for key in ('source_jsonl_sha256','warmup_per_role','gpu_token_budget_per_stage','profile'):
            assert spec[key]==other_spec[key]
        candidate_cfg=read(folder/'verified','server-config.json')
        archive_cfg=read(archive,'server-config.json')
        for key in ('model_path','tp_size','pp_size','max_running_requests','max_micro_batch_size','dtype',
                    'context_length','chunked_prefill_size','disable_overlap_schedule','disable_cuda_graph',
                    'attention_backend','prefill_attention_backend','decode_attention_backend','sampling_backend','random_seed'):
            assert candidate_cfg[key]==archive_cfg[key]
        assert sorted(read(archive,'pool-sizes.json')['allocated_gpu_tokens'])==sorted(read(folder/'verified','pool-sizes.json')['allocated_gpu_tokens'])
        gpu_pair=comparison['archived-gpu/verified']
        result['gpu_normalization_verified']=(gpu_pair['identical_requests']==gpu_pair['requests']==rounds*10 and
                                              gpu_pair['identical_token_positions']==verified['expected_tokens'])
    if (folder/'kvflow/summary.json').exists():
        graph=read(folder/'kvflow','summary.json')
        left=graph['round_latency_s']
        result.update(contemporaneous_kvflow_s=left,kvflow_over_verified=sum(left)/sum(candidate),
            first_round_ratio=left[0]/candidate[0],
            mean_warm_round_ratio=statistics.mean(left[1:])/statistics.mean(candidate[1:]) if rounds>1 else None,
            paired_round_ratios=[a/b for a,b in zip(left,candidate,strict=True)],
            cached_prompt_tokens=dict(kvflow=graph['cached_tokens'],verified=verified['cached_tokens']))
        for dimension in ('allocated_gpu_tokens','device_host_token_pairs'):
            a=read(folder/'kvflow','pool-sizes.json')[dimension]
            b=read(folder/'verified','pool-sizes.json')[dimension]
            assert sorted(a)==sorted(b),f"actual memory budgets differ: {dimension}"
        key='kvflow/verified'
    else:
        key='archived-kvflow/verified'
    pair=comparison[key]
    required_tokens=verified['expected_tokens']
    result['valid_for_comparison']=(pair['identical_requests']==pair['requests']==rounds*10 and
                                    pair['identical_token_positions']==required_tokens and result['verified_extra']>0 and
                                    result['multirow'])
    if (folder/'graph-verified/summary.json').is_file():
        graph_verify=read(folder/'graph-verified','summary.json')
        stats=graph_verify['verification_stats_as_reported']
        gtime=graph_verify['round_latency_s']
        for key in ('allocated_gpu_tokens','device_host_token_pairs'):
            assert sorted(read(folder/'graph-verified','pool-sizes.json')[key])==sorted(read(folder/'verified','pool-sizes.json')[key])
        rows={a:[json.loads(line) for line in (folder/a/'requests.jsonl').read_text().splitlines()] for a in ('verified','kvflow','graph-verified')}
        assert all(r['prompt_sha256']==r1['prompt_sha256']==r2['prompt_sha256'] for r,r1,r2 in zip(*rows.values(),strict=True))
        info=read(folder/'graph-verified','server-config.json')
        result['graph_verifier_control']=dict(
            total_s=sum(gtime),round_s=gtime,graph_updates=graph_verify['graph_updates'],
            graph_http_200=len(re.findall(r'POST /v1/update HTTP/1.1" 200 OK',(folder/'graph-verified/server.log').read_text())),
            hmm_model=info['hmm_cache_model'],prefix_lookahead=info['hmm_cache_prefix_lookahead'],
            graph_over_graph_verified=sum(left)/sum(gtime),graph_verified_over_hmm_verified=sum(gtime)/sum(candidate),
            graph_versus_hmm_rate_difference_pct=(sum(gtime)/sum(candidate)-1)*100,
            correct=comparison['graph-verified/verified']['identical_token_positions']==required_tokens,
            matches_graph_without_verifier=comparison['graph-verified/kvflow']['identical_token_positions']==required_tokens,
            extra=graph_verify['committed_extra_tokens'],counters=stats,cached_tokens=graph_verify['cached_tokens'])
    (folder/'report.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('comparisons','stage_counters')},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('folder',type=Path)
    report(p.parse_args().folder)
