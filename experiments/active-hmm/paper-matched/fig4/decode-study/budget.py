"""Calculate target time budgets from immutable measurements and read BF16 weight headers only."""
from collections import Counter
import json
from pathlib import Path
import statistics
import struct


HERE = Path(__file__).resolve().parent
FIG4 = HERE.parent
ROOT = FIG4.parents[3]
WORK = ROOT / 'experiments/active-hmm'
MODELS = ROOT / 'models/Meta-Llama-3.1-8B'


def project_bytes():
    table = Counter()
    count = 0
    for path in sorted(MODELS.glob('*.safetensors')):
        with path.open('rb') as f:
            header = json.loads(f.read(struct.unpack('<Q', f.read(8))[0]))
        for name, info in header.items():
            if name.startswith('model.layers.') and name.endswith('_proj.weight'):
                begin, end = info['data_offsets']
                assert info['dtype'] == 'BF16'
                table[name.split('.')[-2]] += end - begin
                count += 1
    assert count == 32 * 7 and len(table) == 7
    return count, table


def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]


def main():
    count, sizes = project_bytes()
    # Generous uncharged resident capacity; 73728 KiB L2 + 16384 KiB shared/L1
    # and 32768 KiB register file (NVIDIA Ada architecture whitepaper p.31).
    carried = 2**30
    memory_bw = 1008e9
    spill = sum(sizes.values()) - carried
    seconds = spill / memory_bw
    roof = dict(bf16_decoder_projection_count=count, payload_bytes_by_type=sizes, bytes=sum(sizes.values()),
            cross_token_resident_bytes_assumed=carried, reference_peak_dram_bytes_per_second=memory_bw,
            bytes_to_read_per_step_under_assumptions=spill, ideal_seconds_per_decode_step=seconds,
            source_url='https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30',
            assumptions='Single serial sequence, unchanged ordinary dense BF16 projections and independent launches, no weight compression or speculative/multitoken forward. No parallel sequences, no DRAM compression speedup. Other traffic and kernels cost zero in this optimistic model.')
    reference = {}
    for path in sorted((FIG4 / 'runs-8b').glob('*/[0-9][0-9]-kvflow/summary.json')):
        total = json.loads(path.read_text())
        records = rows(path.parent / 'requests.jsonl')
        n = sum(len(r['output_ids']) - 1 for r in records)
        cfg = json.loads((path.parent / 'server-config.json').read_text())
        assert cfg['dtype'] == 'bfloat16' and cfg['quantization'] is None and cfg['speculative_algorithm'] is None
        assert cfg['tp_size'] == cfg['pp_size'] == 1
        observed_s = total['ten_round_series_s']
        budget = observed_s / 10
        reference[str(path.parent.relative_to(FIG4))] = dict(requests=len(records), total_workflow_seconds=observed_s,
            decode_steps_after_first=n, target_seconds=budget, target_ms_per_step_if_other_work_is_free=1000*budget/n,
            required_dram_TBps_in_roofline_model=spill*n/budget/1e12,
            projected_decode_only_seconds_in_roofline_model=n*seconds)
    pressure = {}
    for path in sorted((WORK/'threshold-8gb/repaired').glob('[0-9][0-9]-*/client/requests.jsonl')):
        records = rows(path)
        n = sum(len(r['output_ids'])-1 for r in records)
        total_s = sum(r['step_s'] for r in records)
        first = sum(r['ttft_s'] for r in records)
        late = sum(r['e2e_s']-r['ttft_s'] for r in records)
        pressure[path.parents[1].name] = dict(step_seconds=total_s, graph_seconds=sum(r['graph_s'] for r in records),
            aggregate_request_ttft_seconds=first, aggregate_first_to_http_completion_seconds=late,
            token_steps_after_first=n, observed_ms_per_late_token_including_http_tail=1000*late/n,
            target_ms_per_late_token_if_everything_else_free=1000*total_s/10/n)
    peer = {}
    for path in sorted((WORK/'peer/keep-tails').glob('*/*-kvflow/client/requests.jsonl')):
        records=rows(path)
        tail=[]; intervals=[]
        for row in records:
            ev = row['token_events']
            assert all(e['count'] == 1 for e in ev) and len(ev) == len(row['output_ids'])
            tail.append(ev[-1]['received_s']-ev[0]['received_s'])
            intervals.extend(b['received_s']-a['received_s'] for a,b in zip(ev,ev[1:]))
        peer[str(path.parents[1].relative_to(WORK/'peer/keep-tails'))] = dict(
            stage_seconds=sum(r['step_s'] for r in records), first_to_last_token_s=sum(tail),
            n_intervals=len(intervals), mean_intertoken_ms=1000*statistics.mean(intervals))
    report = dict(roofline=roof, paper_fig4=reference, reconstructed_b2_8GB_http=pressure,
                  peer_graph_baseline_actual_single_token_events=peer)
    (HERE/'budget.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
