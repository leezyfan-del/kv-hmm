"""Compute unique Radix prefix positions for each phase using the frozen source and actual outputs."""
import json
from pathlib import Path

import run

D=Path(__file__).resolve().parent
BYTES=131072


def radix_union(keys):
    total=0;before=()
    for ids in sorted(keys):
        common=next((i for i,(a,b) in enumerate(zip(before,ids)) if a!=b),min(len(before),len(ids)))
        total+=len(ids)-common
        before=ids
    return total


def profile():
    flows,contract=run.input_contract();templates=[tuple(t) for f in flows for t in f['agents'].values()]
    template=radix_union(templates)
    def info(n):
        return dict(unique_kv_tokens=n,host_decimal_gb=n*BYTES/1e9)
    observations={};only_warm={}
    unique=[]
    for mode in ('gpu','hmm'):
        folder=D/'measured'/mode
        cal=run.records(folder/'calibration-0-requests.jsonl');held=run.records(folder/'heldout-1-requests.jsonl')
        warm=run.records(folder/'warmup.jsonl');assert len(warm)==1280 and {len(r['output_ids']) for r in warm}=={1}
        seen=[];phases={}
        for ri,actual in enumerate((cal,held)):
            lookup={}
            for r in actual:
                f=flows[r['workflow']];step=f['runs'][ri][r['stage']]
                prompt=f['agents'][step['agent']]+step['suffix']
                assert r['agent']==step['agent'] and run.fig.digest(prompt)==r['prompt_sha256']
                lookup[r['rid']]=tuple(prompt+r['output_ids'][:-1])
            assert len(lookup)==640
            cumulative_by_stage=[]
            by_stage=seen.copy()
            for j in range(10):
                by_stage.extend(lookup[r['rid']] for r in actual if r['stage']==j)
                cumulative_by_stage.append(info(radix_union(by_stage)))
            # Actual completion order, sorted by the client completion clock within this round.
            chrono=sorted(actual,key=lambda r:r['end_s']);cold_count=len(seen)
            prefix_mark=[]
            for off in range(0,640,64):
                seen.extend(lookup[r['rid']] for r in chrono[off:off+64])
                prefix_mark.append(dict(completed=len(seen)-cold_count,elapsed_s=max(r['end_s'] for r in chrono[off:off+64]),
                        **info(radix_union(seen))))
            phases['calibration' if ri==0 else 'heldout']=dict(cumulative_by_stage=cumulative_by_stage,
                cumulative_by_actual_completions=prefix_mark,peak_if_all_completed_kv_retained=info(radix_union(seen)))
            if ri==0:
                n=radix_union(seen);seen.extend(templates)
                assert radix_union(seen)==n
                phases['fixed_template_2x_warmup']=info(n)
            else:
                unique.append(radix_union(seen))
                subset=templates.copy();stage_peaks=[]
                for stage in range(10):
                    subset.extend(lookup[r['rid']] for r in actual if r['stage']==stage)
                    stage_peaks.append(info(radix_union(subset)))
                only_warm[mode]=dict(fixed=info(template),by_heldout_stage=stage_peaks,full=info(radix_union(subset)))
        observations[mode]=phases
    assert unique[0]==unique[1]
    logical=info(unique[0]);maxbytes=int(Path('/sys/fs/cgroup/memory.max').read_text())
    sizes={}
    for gb in (96,107,108,120,128,129,132,137,138,150,151,152,160):
        token_slots=int(gb*10**9//BYTES)
        pin=1<<(token_slots*BYTES-1).bit_length()
        sizes[gb]=dict(logical_slots=token_slots,pinned_single_allocation_bytes=pin,pinned_gib=pin//2**30,
            exceeds_cgroup_alone=pin>maxbytes,holds_old_calibration_and_heldout=token_slots>=unique[0],
            holds_new_template_and_heldout=token_slots>=only_warm['gpu']['full']['unique_kv_tokens'])
    assert only_warm['gpu']['full']==only_warm['hmm']['full']
    assert only_warm['gpu']['full']['unique_kv_tokens']==template+640*(256+255)
    spare=sizes[132]['logical_slots']-only_warm['gpu']['full']['unique_kv_tokens']
    assert spare>0 and not sizes[132]['exceeds_cgroup_alone']
    out=dict(clean_protocol_formula='unique static KV plus 640 times (256 dynamic input + 255 output)',clean_protocol=only_warm,
        clean_132gb_spare_slots=spare,clean_132gb_spare_bytes=spare*BYTES,
        input_sha256=contract['source'],bytes_per_kv_position=BYTES,process_cgroup_memory_max=maxbytes,
        static_only=info(template),pre_heldout_host_requirement=observations['gpu']['fixed_template_2x_warmup'],
        full_observed_host_requirement=logical,source_finished_sequence='(origin_input_ids + output_ids)[:-1]',
        minimal_integer_decimal_host_gb=(unique[0]*BYTES+10**9-1)//10**9,
        logical_and_pinned_capacity=sizes,trajectories=observations)
    (D/'host-capacity.json').write_text(json.dumps(out,indent=2)+'\n')
    return out


if __name__=='__main__':
    out=profile()
    print(json.dumps({k:v for k,v in out.items() if k not in ('trajectories','logical_and_pinned_capacity')},indent=2))
