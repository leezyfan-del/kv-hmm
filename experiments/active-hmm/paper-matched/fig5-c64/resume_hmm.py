"""Finish a 16-admission trial after the verified stock graph allocation failure."""
import argparse
from pathlib import Path
import re

import run


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',type=int,required=True)
    args=p.parse_args();out=args.out.resolve();failed=out/'kvflow'
    if (failed/'summary.json').exists() or not (out/'gpu/summary.json').exists():
        raise ValueError('expected a finished GPU-only arm and an incomplete graph arm')
    if (out/'hmm').exists():
        raise FileExistsError(out/'hmm')
    log=(failed/'server.log').read_text(errors='replace')
    err=log.index('Prefill out of memory.')
    match=re.search(r'Available tokens: \d+ \(available_size=(\d+) \+ evictable_size=(\d+)\)',log[err:])
    assert match and 'Try to allocate 256 tokens.' in log[err:err+1000]
    if not (failed/'failure.json').exists():
        counts=lambda f: len(run.records(failed/f))
        data=dict(status='native heldout prefill allocation failure',execution_error='device KV allocation failure',
            free_slots=int(match.group(1)),reported_evictable_slots=int(match.group(2)),saved_log=run.sha(failed/'server.log'),
            real_calibration_requests=counts('calibration-0-requests.jsonl'),prewarm_requests=counts('warmup.jsonl'),
            finished_heldout_requests=counts('heldout-1-requests.jsonl'),
            kernel_cgroup_memory_events_after=dict(s.split() for s in Path('/sys/fs/cgroup/memory.events').read_text().splitlines()))
        run.fig.write_json(failed/'failure.json',data)
        (failed/'allocation-failure.log').write_text(log[max(0,err-3000):err+16000])
    flows,_=run.input_contract()
    run.measure('hmm',out,args.device,flows)
    import report
    report.analyze(out)


if __name__=='__main__':
    main()
