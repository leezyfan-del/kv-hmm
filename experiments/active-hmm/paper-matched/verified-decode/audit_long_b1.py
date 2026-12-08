"""Independent CPU checks for the six complete GPU1 runs and the source token file."""
from collections import Counter
import gzip
import hashlib
import itertools
import json
from pathlib import Path
import re
import statistics
import struct


HERE = Path(__file__).resolve().parent
D = HERE/'long-b1'
DATA = HERE.parents[3]/'datasets/synthetic/fig4-4096-256-b1.jsonl.gz'
ORDER = ('kvflow', 'hmm-verify', 'kvflow-period', 'hmm-period', 'hmm-period-refresh', 'kvflow-period-refresh')


def read(path):
    return json.loads(path.read_text())


def main():
    compressed = DATA.read_bytes()
    plain = gzip.decompress(compressed)
    source = json.loads(plain)
    trace = []
    for n, invocation in enumerate(source['runs'],1):
        for j, event in enumerate(invocation,1):
            input_ids = source['agents'][event['agent']] + event['suffix']
            digest = hashlib.sha256(struct.pack('<' + 'I'*len(input_ids),*input_ids)).hexdigest()
            trace.append((f'fig4-4096-256-b1-invocation-{n}-stage-{j}',event['agent'],n,j,digest,len(input_ids)))
    assert len(trace) == 100
    rows, modes = {}, {}
    budgets = None
    for name in ORDER:
        path = D/name
        spec = read(path/'spec.json')
        launch = read(path/'launch.json')
        cfg = read(path/'server-config.json')
        summary = read(path/'summary.json')
        input_hash = hashlib.sha256(compressed).hexdigest()
        assert input_hash == spec['profile']['sha256'] and hashlib.sha256(plain).hexdigest() == spec['source_jsonl_sha256']
        keys = ('dtype','tp_size','pp_size','context_length','max_total_tokens','hicache_size','max_running_requests',
                'disable_overlap_schedule','disable_cuda_graph','chunked_prefill_size','page_size','mem_fraction_static',
                'attention_backend','decode_attention_backend','prefill_attention_backend','sampling_backend','random_seed',
                'hicache_write_policy','enable_holding','load_ahead_step','model_path')
        settings = {k:cfg[k] for k in keys}
        logs = (path/'server.log').read_text(errors='replace')
        match = re.search(r'device size: (\d+), host size: (\d+)',logs)
        assert match and match.groups() == ('13920','91552')
        assert launch['environment']['CUDA_VISIBLE_DEVICES'] == '1'
        settings.update(gpu_slots=int(match.group(1)),host_slots=int(match.group(2)),physical_gpu=1)
        assert budgets is None or settings == budgets
        budgets = settings
        r = [json.loads(line) for line in (path/'requests.jsonl').read_text().splitlines()]
        keys = ('rid','agent','round','stage','prompt_sha256','prompt_tokens')
        assert [tuple(item[k] for k in keys) for item in r] == trace
        assert all(item['finish_reason'] == {'type':'length','length':256} and len(item['output_ids'])==256 for item in r)
        assert [item['cached_tokens'] for item in r] == [4096]*100
        rows[name] = r
        counts = read(path/'internal-after.json')[0]
        elapsed=summary['ten_round_series_s']
        modes[name]=dict(commit=launch['source_commit'],elapsed_s=elapsed,round_sample_sd_s=statistics.stdev(summary['round_latency_s']),
            total_generation_http_s=sum(item['generate_s'] for item in r),graph_api_s=sum(item['graph_s'] for item in r) if name.startswith('kvflow') else 0,
            effective_output_tokens_s=25600/elapsed,output_tokens=25600,prompt_matches=409600,
            verify=counts.get('verified_decode_stats'),role_hmm=counts.get('hmm_cache_stats'))
    comparisons={}
    for a,b in itertools.combinations(ORDER,2):
        diffs=[]
        same_ids=0
        for left,right in zip(rows[a],rows[b],strict=True):
            x,y=left['output_ids'],right['output_ids']
            indices=[i for i,(u,v) in enumerate(zip(x,y,strict=True)) if u!=v]
            same_ids+=len(x)-len(indices)
            if indices:
                i=indices[0]
                diffs.append(dict(rid=left['rid'],first_zero_based=i,first_tokens=[x[i],y[i]],different_positions=len(indices)))
        comparisons[a+' vs '+b]=dict(exact_sequences=100-len(diffs),equal_positions=same_ids,mismatches=diffs)
    # Post-hoc diagnostics: forecast next token using exactly two prior matching periods, shortest period first.
    forecast=Counter(total_after_first=0)
    for response in rows['kvflow']:
        seq=response['output_ids']
        for i in range(1,len(seq)):
            forecast['total_after_first']+=1
            for period in range(1,min(8,i//2)+1):
                if seq[i-2*period:i-period] != seq[i-period:i]:
                    continue
                forecast['has_recent_period']+=1
                forecast['one_step_match']+=int(seq[i]==seq[i-period])
                break
    out=dict(source_sha256=input_hash, order=ORDER,common_budget=budgets,all_inputs_traced=True,arms=modes,
             parity=comparisons,baseline_output_description=forecast)
    (D/'independent-audit.json').write_text(json.dumps(out,indent=2)+'\n')
    print(len(modes),len(comparisons),sum(p['exact_sequences']==100 for p in comparisons.values()))


if __name__ == '__main__':
    main()
