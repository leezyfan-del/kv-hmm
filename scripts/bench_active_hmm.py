"""Run controlled generation and graph requests on an already running KVFlow server."""
import argparse
import gzip
import hashlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

import requests

from make_traces import workflow

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'source/KVFlow/scripts'))
from bench_hmm_workflow import generate


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def write_rows(path, rows):
    with path.open('w') as out:
        for row in rows:
            out.write(json.dumps(row) + '\n')


def make_workload(profile, cohort, instances, instance_offset=0):
    """Fixed role templates across cohorts, distinct workflow IDs, branches and suffixes."""
    if profile in ('smoke', 'fig4-4096-32-b2'):
        name = 'smoke-4090' if profile == 'smoke' else profile
        with gzip.open(ROOT / f'datasets/synthetic/{name}.jsonl.gz', 'rt') as handle:
            original = json.loads(next(handle))
        agents, stages = original['agents'], original['stages']
        if profile == 'fig4-4096-32-b2' and stages != [[str(i*2),str(i*2+1)] for i in range(10)]:
            raise ValueError('Long-context role IDs differ from the training task')
    else:
        source = workflow(2025, 0, branches=2, fixed=512, dynamic=32, rounds=1)
        agents, stages = source['agents'], source['stages']
        if profile == 'shared-executor':
            # The identical executor request at odd stages hides the current lane.
            # Only the previous even-stage role reveals it; the next even-stage role
            # keeps that lane with probability .88. No lane label enters /generate.
            stages = [choices if stage % 2 == 0 else choices[:1]
                      for stage,choices in enumerate(stages)]
            agents = {role: agents[role] for choices in stages for role in choices}
    runs = []
    for index in range(instance_offset, instance_offset+instances):
        rng = random.Random(f'active-hmm/{profile}/{cohort}/{index}')
        branch = rng.randrange(len(stages[0]))
        steps = []
        for stage, choices in enumerate(stages):
            # A default branch can change at each stage. The graph knows the possible
            # successors and their stage distance but does not know the random choice.
            if len(choices) == 2 and rng.random() < 0.12:
                branch = 1 - branch
            agent = choices[branch] if len(choices) == 2 else choices[0]
            suffix = [rng.randrange(256, 32000) for _ in range(32)]
            steps.append((stage, agent, agents[agent] + suffix))
        runs.append((f'{profile}-{cohort}-{index}', steps))
    return agents, stages, runs


def update_graph(session, url, stages, stage, agent, tick):
    distance = {key: (pos - stage) % len(stages) for pos, choices in enumerate(stages) for key in choices}
    for sibling in stages[stage]:
        if sibling != agent:
            distance[sibling] = len(stages)
    by_distance = {}
    for key, value in distance.items():
        by_distance.setdefault(value, []).append(key)
    res = session.post(url + '/v1/update', json=dict(agent_data=distance, timestep_data=by_distance,
                                                     timestep_cnt=tick), timeout=60)
    res.raise_for_status()
    if res.json().get('status') != 'success':
        raise RuntimeError(res.text)


def replay(args):
    args.out.mkdir(parents=True, exist_ok=False)
    agents, stages, runs = make_workload(args.profile, args.cohort, args.instances, getattr(args, 'instance_offset', 0))
    config = None
    with requests.Session() as session:
        session.trust_env = False
        reply = session.get(args.url + '/get_server_info', timeout=90)
        reply.raise_for_status()
        config = reply.json()
        if not config['enable_hierarchical_cache'] or not config['enable_holding'] or config['disable_prefetch']:
            raise ValueError('This benchmark requires KVFlow hierarchical cache, holding and prefetch.')
        write_json(args.out / 'server-config.json', config)
        # The reproduction primes every fixed prefix twice. Warmup traffic uses a
        # separate handle-less request and is excluded from timed/training cohorts.
        for agent, prefix in agents.items():
            for _ in range(2):
                res = session.post(args.url + '/generate', json=dict(input_ids=prefix, agent_id=agent,
                                   sampling_params=dict(max_new_tokens=1, temperature=0, ignore_eos=True)), timeout=180)
                res.raise_for_status()
                if len(res.json()['output_ids']) != 1:
                    raise RuntimeError(res.text)
        audit = getattr(args, 'audit_server_log', None)
        if audit:
            before = session.get(args.url + '/get_server_info', timeout=60)
            before.raise_for_status()
            write_json(args.out / 'internal-before.json', before.json()['internal_states'])
            log_start = audit.stat().st_size
        new_tokens = 32 if args.profile == 'fig4-4096-32-b2' else 8
        fixed = len(next(iter(agents.values())))
        rows = []
        start = time.perf_counter()
        try:
            for wid, steps in runs:
                for step, (stage, agent, ids) in enumerate(steps):
                    payload = dict(rid=f'{wid}-{step}', workflow_id=wid, agent_id=agent, input_ids=ids,
                                   stream=True, sampling_params=dict(temperature=0, max_new_tokens=new_tokens, ignore_eos=True))
                    req_start = time.perf_counter()
                    if args.graph:
                        update_graph(session, args.url, stages, stage, agent, len(rows))
                    update = time.perf_counter() - req_start if args.graph else 0.0
                    result = generate(session, args.url, payload)
                    step_s = time.perf_counter() - req_start
                    digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
                    rows.append(dict(rid=payload['rid'], workflow_id=wid, agent=agent, stage=stage,
                                     prompt_sha256=digest, graph_s=update, step_s=step_s, **result))
        except Exception:
            write_rows(args.out / 'partial-requests.jsonl', rows)
            raise
        elapsed = time.perf_counter() - start
        if audit:
            after = session.get(args.url + '/get_server_info', timeout=60)
            after.raise_for_status()
            write_json(args.out / 'internal-after.json', after.json()['internal_states'])
            write_json(args.out / 'measured-log-range.json', [log_start, audit.stat().st_size])
    write_rows(args.out / 'requests.jsonl', rows)
    summary = dict(profile=args.profile, cohort=args.cohort, graph=args.graph, instances=args.instances,
                   requests=len(rows), elapsed_s=elapsed, req_s=len(rows) / elapsed,
                   output_tokens_s=sum(len(r['output_ids']) for r in rows)/elapsed,
                   cached_tokens=sum(r['cached_tokens'] for r in rows),
                   prompt_tokens=len(rows)*(fixed+32), generated_tokens=len(rows)*new_tokens,
                   fixed_tokens=fixed, steps_with_full_prefix_cached=sum(r['cached_tokens'] >= fixed for r in rows))
    for field in ('graph_s', 'ttft_s', 'e2e_s', 'step_s'):
        values = sorted(1000*r[field] for r in rows)
        summary[field[:-2]+'_mean_ms'] = statistics.mean(values)
        summary[field[:-2]+'_p50_ms'] = statistics.median(values)
        summary[field[:-2]+'_p95_ms'] = values[math.ceil(len(values)*.95)-1]
    adjusted = sorted(1000*(r['graph_s']+r['ttft_s']) for r in rows)
    summary['step_ttft_p50_ms'] = statistics.median(adjusted)
    summary['step_ttft_p95_ms'] = adjusted[math.ceil(len(adjusted)*.95)-1]
    write_json(args.out/'summary.json', summary)
    print(json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:18158')
    parser.add_argument('--profile', choices=('smoke','branch','shared-executor','fig4-4096-32-b2'), default='branch')
    parser.add_argument('--cohort', required=True, help='Independent workload seeds and workflow IDs')
    parser.add_argument('--instances', type=int, default=4)
    parser.add_argument('--instance-offset', type=int, default=0)
    parser.add_argument('--graph', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.instances < 1:
        parser.error('Expected positive --instances')
    replay(args)


if __name__ == '__main__':
    main()
