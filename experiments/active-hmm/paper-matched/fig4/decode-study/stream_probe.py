"""Two complete serial Figure 4 rounds with the timing of each real output token."""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import time
from types import SimpleNamespace
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fig4_driver", HERE.parent / 'run.py')
fig4 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fig4)
native_generate = fig4.generate
PROFILE = 'fig4-8192-32-b1'
ROUNDS = 2


def read_events(lines, started_ns):
    events, tokens = [], []
    meta = None
    done = False
    for line in lines:
        arrival = time.perf_counter_ns() - started_ns
        if not line.startswith(b'data: '):
            continue
        if line == b'data: [DONE]':
            done = True
            break
        body = json.loads(line[6:])
        if 'error' in body:
            raise RuntimeError(body['error'])
        new = body['output_ids']
        if new:
            events.append(dict(t_ns=arrival, tokens=len(new)))
            tokens.extend(new)
        meta = body['meta_info']
    if not done or not events or meta is None or meta['completion_tokens'] != len(tokens):
        raise ValueError("Missing final SSE marker or inconsistent token metadata")
    return dict(output_ids=tokens, meta_info=meta), events


def logger(out):
    def generate(session, url, ids, role, count, **extra):
        if 'rid' not in extra:
            return native_generate(session,url,ids,role,count,**extra)
        payload = dict(input_ids=ids,agent_id=role,stream=True,sampling_params=dict(
            temperature=0, ignore_eos=True, max_new_tokens=count), **extra)
        start = time.perf_counter_ns()
        with session.post(url+'/generate', json=payload, stream=True, timeout=300) as http:
            http.raise_for_status()
            if 'chunked' not in http.headers.get('Transfer-Encoding', '').lower():
                raise RuntimeError('This timing probe expects chunked SSE on local HTTP/1.1')
            # Read a complete transfer chunk as soon as urllib3 obtains it.
            body, events = read_events(http.iter_lines(chunk_size=None), start)
        end = time.perf_counter_ns()
        meta = body['meta_info']
        assert meta['id'] == extra['rid'] and meta['finish_reason']['type'] == 'length'
        assert len(body['output_ids']) == count and meta['prompt_tokens'] == len(ids)
        row = dict(rid=extra['rid'], events=events, send_ns=start, client_end_ns=end,
                   prompt_sha256=fig4.prompt_digest(ids), output_sha256=fig4.prompt_digest(body['output_ids']))
        with (out/'token-events.jsonl').open('a') as file:
            file.write(json.dumps(row)+'\n')
        return body
    return generate


def load(path):
    return [json.loads(x) for x in path.read_text().splitlines()]


def analyze(arm, out):
    references = sorted((HERE.parent/'runs-8b'/PROFILE).glob(f'[0-9][0-9]-{arm}/requests.jsonl'))
    if not references:
        raise FileNotFoundError(f'No existing {arm} reference')
    records = load(out/'requests.jsonl')
    timing = load(out/'token-events.jsonl')
    reference = load(references[0])[:10*ROUNDS]
    assert len(records) == len(timing) == len(reference) == 10*ROUNDS
    clocks = dict(before_first_ns=0, first_to_last_ns=0, last_to_http_end_ns=0)
    single_events = 0
    mismatch = []
    intervals = []
    for row, timer, previous in zip(records,timing,reference,strict=True):
        assert row['rid'] == timer['rid'] == previous['rid']
        assert row['prompt_sha256'] == timer['prompt_sha256'] == previous['prompt_sha256']
        assert row['finish_reason'] == previous['finish_reason']
        assert timer['output_sha256'] == fig4.prompt_digest(row['output_ids'])
        if row['output_ids'] != previous['output_ids']:
            mismatch.append(row['rid'])
        events = timer['events']
        first, last = events[0]['t_ns'], events[-1]['t_ns']
        assert sum(e['tokens'] for e in events) == len(row['output_ids'])
        if all(e['tokens'] == 1 for e in events):
            single_events += 1
            intervals += [b['t_ns']-a['t_ns'] for a,b in zip(events,events[1:])]
        clocks['before_first_ns'] += first
        clocks['first_to_last_ns'] += last-first
        clocks['last_to_http_end_ns'] += timer['client_end_ns']-timer['send_ns']-last
    profile = json.loads((out/'summary.json').read_text())
    total = sum(profile['round_latency_s'])
    tail = clocks['first_to_last_ns'] / 1e9
    return dict(requests=len(records), output_reference=str(references[0]),
                output_matches_nonstream=len(records)-len(mismatch), mismatch_rids=mismatch,
                every_token_separately_observed_requests=single_events,
                pooled_mean_separate_intertoken_ms=statistics.mean(intervals)/1e6 if intervals else None,
                summed_http_clocks_s={k.removesuffix('_ns'):v/1e9 for k,v in clocks.items()},
                summed_graph_s=sum(row['graph_s'] for row in records), round_latency_s=profile['round_latency_s'],
                target_seconds_for_10x_of_this_run=total/10,
                ceiling_if_observed_first_to_last_time_is_unchanged=total/tail)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--include-gpu-only', action='store_true')
    args = parser.parse_args()
    output = args.out.resolve()
    output.mkdir(exist_ok=False, parents=True)
    opts = SimpleNamespace(device=args.device, rounds=ROUNDS, out=output, model='Meta-Llama-3.1-8B',
        baseline=fig4.root/'runtime/kvflow-ab-baseline',candidate=fig4.root/'runtime/kvflow-hmm-confirmed',
        tokens=24864,host_gib=15)
    results = {}
    order = ('kvflow', 'hmm', 'gpu') if args.include_gpu_only else ('kvflow', 'hmm')
    for index, arm in enumerate(order, 1):
        path = output / PROFILE / f'{index:02d}-{arm}'
        with patch.object(fig4, 'generate', logger(path)):
            fig4.run_arm(opts, PROFILE, arm, index)
        results[arm] = analyze(arm, path)
        (output/'latency.json').write_text(json.dumps(results, indent=2)+'\n')
    left, right = (load(output / PROFILE / label / 'requests.jsonl') for label in ('01-kvflow', '02-hmm'))
    changed = []
    for a, b in zip(left, right, strict=True):
        assert all(a[field] == b[field] for field in ('rid', 'agent', 'prompt_sha256', 'finish_reason'))
        if a['output_ids'] != b['output_ids']:
            changed.append(a['rid'])
    comparison = dict(policies=results, cross_arm_full_output_sequences_equal=len(left)-len(changed),
                      requests_per_policy=len(left), cross_arm_mismatch_rids=changed)
    (output/'comparison.json').write_text(json.dumps(comparison, indent=2)+'\n')


if __name__ == '__main__':
    main()
