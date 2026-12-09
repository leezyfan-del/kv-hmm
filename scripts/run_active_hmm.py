"""Launch isolated KVFlow servers, run paired requests, and check generated-token equality."""
import argparse
import json
import os
import re
import signal
import hashlib
import socket
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import requests

from bench_active_hmm import ROOT, replay, write_json


def record_policy_launch(out, pid, backend):
    proc = Path('/proc') / str(pid)
    cmd = (proc/'cmdline').read_bytes().rstrip(b'\0').decode().split('\0')
    visible = {}
    for entry in (proc/'environ').read_bytes().split(b'\0'):
        key, _, value = entry.partition(b'=')
        if key in (b'CUDA_VISIBLE_DEVICES', b'PYTHONPATH', b'HF_HUB_OFFLINE'):
            visible[key.decode()] = value.decode()
    git = ['git', '-C', str(backend)]
    diff = subprocess.check_output([*git, 'diff', '--binary', 'HEAD'])
    if diff:
        (out/'source-changes.patch').write_bytes(diff)
    helpers = [Path(__file__), ROOT/'scripts/bench_active_hmm.py', ROOT/'scripts/serve.sh',
               ROOT/'scripts/make_traces.py', ROOT/'source/KVFlow/scripts/bench_hmm_workflow.py']
    policy_files = sorted((backend/'python/sglang/srt/hmm_shadow').glob('*.py'))
    files = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in helpers + policy_files}
    write_json(out/'launch.json', dict(source_tree=str(backend), command=cmd, environment=visible,
               source_commit=subprocess.check_output([*git,'rev-parse','HEAD'], text=True).strip(),
               source_diff_sha256=hashlib.sha256(diff).hexdigest(), file_sha256=files))


def serve_one(args, arm, out):
    out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    long = args.profile == 'fig4-4096-32-b2'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.device, KVFLOW_PORT=str(port),
               KVFLOW_CONTEXT='4200' if long else '1536',
               KVFLOW_TOKENS=str(args.tokens or (12288 if long else 3072)),
               KVFLOW_HOST_GIB='12' if long else '2',
               KVFLOW_LOG_LEVEL='debug' if args.audit else args.log_level)
    host_gib = getattr(args, 'host_gib', None)
    if host_gib is not None:
        if host_gib <= 0:
            raise ValueError("Host KV budget must be positive")
        env['KVFLOW_HOST_GIB'] = str(host_gib)
    backend = args.candidate_source.resolve()
    active = arm.startswith('hmm') or arm in ('markov','uniform')
    policy_model = args.model
    if arm == 'markov':
        policy_model = args.markov_model
    elif arm == 'uniform':
        policy_model = args.uniform_model
    graph = arm in ('kvflow', 'hmm-graph')
    if not active and not args.audit:
        backend = args.baseline_source.resolve()
        if not (backend/'python/sglang/srt/server_args.py').is_file():
            raise ValueError(f'Missing baseline checkout: {backend}')
        if subprocess.check_output(['git', '-C', str(backend), 'status', '--porcelain']).strip():
            raise ValueError('Use a clean checkout for the original KVFlow baseline.')
    env['PYTHONPATH'] = str(backend/'python') + os.pathsep + str(backend) + os.pathsep + env.get('PYTHONPATH', '')
    url = f'http://127.0.0.1:{port}'
    command = [str(ROOT/'scripts/serve.sh'), 'Meta-Llama-3.1-8B', 'kvflow']
    if getattr(args, 'audit_waits', False):
        if not args.audit:
            raise ValueError('--audit-waits requires --audit on both instrumented arms')
        command.append('--hicache-wait-metrics')
    if args.audit:
        command.extend(['--hmm-shadow-log', str((out/'shadow.jsonl').resolve())])
    if active:
        if policy_model is None or not policy_model.is_file():
            raise ValueError('An active-policy run requires a fitted --model.')
        command.extend(['--hmm-cache-model', str(policy_model.resolve())])
        command.extend(getattr(args, 'candidate_flag', []))
    with (out/'server.log').open('w') as log:
        proc = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise ValueError(f'Server exited {proc.returncode}, see {out}/server.log')
                try:
                    if requests.get(url+'/get_model_info', timeout=2).ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise ValueError(f'Server readiness timeout, see {out}/server.log')
            record_policy_launch(out, proc.pid, backend)
            provenance = dict(backend=str(backend), commit=subprocess.check_output(
                ['git','-C',str(backend),'rev-parse','HEAD'], text=True).strip(),
                arm=arm, driver=str(Path(__file__).resolve()), gpu=args.device,
                clones=json.loads(policy_model.read_text())['clones'] if active else None,
                model_sha256=(hashlib.sha256(policy_model.read_bytes()).hexdigest() if active else None))
            write_json(out/'policy-source.json', provenance)
            replay(SimpleNamespace(out=out/'client', url=url, profile=args.profile,
                                   instances=args.instances, instance_offset=getattr(args, "instance_offset", 0), cohort=args.cohort, graph=graph,
                                   audit_server_log=out/'server.log' if args.audit else None))
        finally:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                pass
    logtext = (out/'server.log').read_text(errors='replace')
    if any(marker in logtext for marker in ('Traceback (most recent call last)', '[Prefetch] Exception',
                                             'Error during load operation', 'loading failed')):
        raise ValueError(f'Cache/generation failure, see {out}/server.log')
    if args.audit:
        audit_transfers(out)


def audit_transfers(out):
    begin, end = json.loads((out/'client/measured-log-range.json').read_text())
    with (out/'server.log').open('rb') as stream:
        stream.seek(begin)
        body = stream.read(end-begin).decode(errors='replace')
    h2d = [(int(priority),int(length)) for priority,length in
           re.findall(r'\[Load\]\[submit\] back priority=(\d+) total_len=(\d+)', body)]
    d2h = list(map(int, re.findall(r'Write back node \d+ to host, len (\d+)', body)))
    rows = [json.loads(l) for l in (out/'shadow.jsonl').read_text().splitlines()]
    response = [json.loads(l) for l in (out/'client/requests.jsonl').read_text().splitlines()]
    if {r['rid'] for r in rows} != {r['rid'] for r in response} or len(rows) != len(response):
        raise ValueError('Incomplete initial prefix-match diagnostic trace')
    cfg = json.loads((ROOT/'models/Meta-Llama-3.1-8B/config.json').read_text())
    dim = cfg.get('head_dim', cfg['hidden_size']//cfg['num_attention_heads'])
    # Two K/V matrices, two bytes per BF16 scalar, one GPU hosts every layer.
    per_token = 2*2*dim*cfg['num_key_value_heads']*cfg['num_hidden_layers']
    h2d_tokens = sum(length for _,length in h2d)
    d2h_tokens = sum(d2h)
    report = dict(requests=len(rows), device_first_match_tokens=sum(r['device_matched_tokens'] for r in rows),
                  host_first_match_tokens=sum(r['host_matched_tokens'] for r in rows),
                  kv_bytes_per_token=per_token, h2d_submitted_operations=len(h2d),
                  h2d_submitted_tokens=h2d_tokens, h2d_logical_bytes=h2d_tokens*per_token,
                  d2h_write_requests=len(d2h), d2h_requested_tokens=d2h_tokens,
                  d2h_requested_logical_bytes=d2h_tokens*per_token,
                  h2d_priority0_operations=sum(p == 0 for p,_ in h2d),
                  h2d_priority1_operations=sum(p == 1 for p,_ in h2d),
                  h2d_lookahead_operations=sum(p >= 2 for p,_ in h2d))
    before = json.loads((out/'client/internal-before.json').read_text())[0].get('hmm_cache_stats', {})
    after = json.loads((out/'client/internal-after.json').read_text())[0].get('hmm_cache_stats', {})
    if after:
        report['hmm_counters_delta'] = {k: v-before.get(k, 0) for k,v in after.items()}
    write_json(out/'transfer-audit.json', report)


def compare(dirs):
    measures = {}
    reference = config = None
    ordered = []
    invariants = ('model_path', 'dtype', 'chunked_prefill_size', 'context_length', 'max_total_tokens',
                  'hicache_size', 'enable_holding', 'load_ahead_step', 'evict_pri_level', 'random_seed',
                  'decode_attention_backend', 'prefill_attention_backend', 'tp_size', 'pp_size',
                  'mem_fraction_static', 'max_running_requests', 'hicache_write_policy',
                  'sampling_backend', 'page_size', 'enable_hierarchical_cache', 'disable_kv_pf')
    for path in dirs:
        summary = json.loads((path/'client/summary.json').read_text())
        rows = [json.loads(l) for l in (path/'client/requests.jsonl').read_text().splitlines()]
        raw_config = json.loads((path/'client/server-config.json').read_text())
        budgets = {k: raw_config[k] for k in invariants}
        payloads = [(r['rid'], r['agent'], r['prompt_sha256'], r['finish_reason'], r['output_ids']) for r in rows]
        if reference is not None:
            if budgets != config:
                changed = [k for k in budgets if budgets[k] != config[k]]
                raise ValueError(f'Incomparable serving parameters at {path}: {changed}')
            if len(reference) != len(payloads):
                raise ValueError(f'Request count differs at {path}: {len(payloads)} vs {len(reference)}')
            mismatches = [dict(expected=a, observed=b) for a,b in zip(reference,payloads) if a != b]
            if mismatches:
                write_json(path/'comparison-mismatches.json', mismatches)
                raise ValueError(f'{len(mismatches)} requests differ; see {path}/comparison-mismatches.json')
        reference, config = payloads, budgets
        source = json.loads((path/'policy-source.json').read_text())
        arm = source['arm']
        if arm == 'hmm' and source.get('clones') == 1:
            arm = 'markov'
        measures.setdefault(arm, []).append(summary)
        ordered.append((arm, summary))
    keys = ('req_s', 'output_tokens_s', 'step_p50_ms', 'step_p95_ms', 'step_ttft_p50_ms',
            'step_ttft_p95_ms', 'graph_mean_ms', 'ttft_p50_ms', 'ttft_p95_ms', 'e2e_p50_ms',
            'e2e_p95_ms', 'cached_tokens')
    result = dict(compared_runs=[str(p) for p in dirs], requests_per_run=len(reference),
                  verified_output_tokens_per_run=sum(len(row[-1]) for row in reference),
                  equal_requests_outputs_finish_reasons_and_budgets=True, median_of_run_metrics={})
    for arm, runs in measures.items():
        result['median_of_run_metrics'][arm] = {k: statistics.median(r[k] for r in runs) for k in keys}
    if 'hmm' in measures and 'kvflow' in measures:
        base, active = (result['median_of_run_metrics'][a] for a in ('kvflow','hmm'))
        result['graph_free_hmm_over_kvflow_throughput'] = active['req_s']/base['req_s']
    if len(ordered) % 2 == 0:
        pairs = [dict(ordered[i:i+2]) for i in range(0,len(ordered),2)]
        if all(set(pair) == {'hmm','kvflow'} for pair in pairs):
            result['paired_throughput_ratios'] = [pair['hmm']['req_s']/pair['kvflow']['req_s']
                                                  for pair in pairs]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    bench = sub.add_parser('run')
    bench.add_argument('--root', required=True, type=Path)
    bench.add_argument('--order', default='kvflow,hmm,hmm,kvflow')
    bench.add_argument('--start', type=int, default=1, help='First run index in this output directory')
    bench.add_argument('--model', type=Path)
    bench.add_argument('--uniform-model', type=Path,
                       help='One-clone training vocabulary with fixed uniform probabilities, for the uniform arm')
    bench.add_argument('--markov-model', type=Path, help='Fixed clones=1 model for the markov arm')
    bench.add_argument('--candidate-flag', action='append', default=[],
                       help='Additional option on HMM arms, e.g. --candidate-flag=--hicache-bulk-load')
    bench.add_argument('--device', default='0')
    bench.add_argument('--candidate-source', type=Path, default=ROOT/'source/KVFlow',
                       help='Candidate policy checkout, or an immutable experiment snapshot')
    bench.add_argument('--baseline-source', type=Path, default=ROOT/'runtime/kvflow-ab-baseline',
                       help='Clean worktree of the untouched KVFlow reproduction')
    bench.add_argument('--host-gb', '--host-gib', dest='host_gib', type=int,
                       help='Host KV budget in decimal GB, as counted by native --hicache-size')
    bench.add_argument('--tokens', type=int, help='Override the profile GPU KV token budget')
    bench.add_argument('--profile', choices=['smoke','branch','shared-executor','fig4-4096-32-b2'], default='branch')
    bench.add_argument('--instances', type=int, default=4)
    bench.add_argument('--instance-offset', type=int, default=0)
    bench.add_argument('--cohort', default='heldout')
    bench.add_argument('--audit-waits', action='store_true', help='Record scheduler-observed host KV wait intervals.')
    bench.add_argument('--audit', action='store_true',
                       help='Separate matched-token/transfer diagnostic using the instrumented checkout for both arms')
    bench.add_argument('--log-level', choices=['info','debug'], default='info')
    comp = sub.add_parser('compare')
    comp.add_argument('dirs', nargs='+', type=Path)
    comp.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'compare':
        result = compare(args.dirs)
        write_json(args.out, result)
        print(json.dumps(result, indent=2))
        return
    order = args.order.split(',')
    if not set(order) <= {'kvflow', 'kvflow-no-graph', 'hmm', 'hmm-graph', 'markov', 'uniform'}:
        parser.error('Unknown arm in --order')
    for index, arm in enumerate(order, args.start):
        serve_one(args, arm, args.root / f'{index:02}-{arm}')


if __name__ == '__main__':
    main()
