"""Read and check Figure 5 inputs without loading model weights or using a GPU."""
import argparse
import asyncio
from collections import Counter
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
import struct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[4]
DATA=ROOT/'datasets/synthetic'
NAMES=('fig5-llama-512-c128','fig5-qwen-512-c20','fig5-qwen-1024-c10','fig5-llama-1024-c64')
REFERENCE=HERE.parents[1]/'pp3-verified/delivery63/verified'


def read(p):
    return json.loads(p.read_text())


def digest(b):
    return hashlib.sha256(b).hexdigest()


def token_sha(ids):
    return digest(struct.pack(f'<{len(ids)}I',*ids))


def unique_keys(keys):
    before=[];total=0
    for seq in sorted(keys):
        common=next((i for i,(a,b) in enumerate(zip(before,seq)) if a!=b),min(len(before),len(seq)))
        total+=len(seq)-common;before=seq
    return total


async def schedule_check(lanes,stages):
    """Instrument a fake transport with a slow first lane and simultaneous first RPCs."""
    gate=asyncio.Event();continuation=asyncio.Event()
    inflight=starts=peak=0;seen=[]
    async def lane(i):
        nonlocal inflight,starts,peak
        for stage in range(stages):
            inflight+=1;peak=max(peak,inflight)
            if stage==0:
                starts+=1
                if starts==lanes:gate.set()
                await gate.wait()
                if i==0 and lanes>1:await continuation.wait()
            if i==1 and stage==1:continuation.set()
            await asyncio.sleep(0);inflight-=1;seen.append((i,stage))
    await asyncio.gather(*(lane(i) for i in range(lanes)))
    assert peak==lanes and inflight==0 and len(seen)==lanes*stages
    assert all([j for ix,j in seen if ix==i]==list(range(stages)) for i in range(lanes))
    assert lanes==1 or seen.index((1,1))<seen.index((0,1))
    return dict(mock_transport=True,lanes=lanes,completed=len(seen),peak=peak,all_lanes_follow_own_previous_stage=True)


def pp_evidence():
    spec=read(REFERENCE/'spec.json');cfg=read(REFERENCE/'server-config.json');raw=(REFERENCE/'server.log').read_text(errors='replace')
    assert spec['pp_partition']==[21,22,21] and cfg['max_running_requests']==cfg['max_micro_batch_size']==1
    pools={int(rank):[int(dev),int(host)] for rank,dev,host in re.findall(r'PP(\d+)\] WARNING device size: (\d+), host size: (\d+)',raw)}
    slack={int(rank):float(free) for rank,free in re.findall(r'PP(\d+)\] INFO max_total_num_tokens=.+?available_gpu_mem=([\d.]+) GB',raw)}
    assert [pools[i] for i in range(3)]==[[10240,93005],[10240,88778],[10240,93005]]
    return dict(source='pp3-verified/delivery63/verified',revision=spec['backend'],data=spec['profile']['profile'],
                measured_pp_layers=spec['pp_partition'],actual_device_host_slots_by_rank=pools,
                logged_post_init_available_gpu_by_rank=slack,server_running=cfg['max_running_requests'],
                max_microbatch=cfg['max_micro_batch_size'],evidence_scope='Figure 4 single request, not G5 concurrent')


def profile(name,manifest):
    desc=next(x for x in manifest if x['profile']==name);fixed=desc['fixed_tokens'];dynamic=desc['dynamic_tokens'];new=desc['new_tokens']
    f=DATA/desc['file'];image=f.read_bytes();assert digest(image)==desc['sha256']
    text=gzip.decompress(image);lines=text.splitlines();lanes=desc['workflows'];stages=desc['stages']
    assert len(lines)==lanes and dynamic==new==256 and stages==10 and desc['branches']==1
    model='Meta-Llama-3.1-8B' if 'llama' in name else 'Qwen2.5-32B'
    config=read(ROOT/'models'/model/'config.json');hd=config['hidden_size']//config['num_attention_heads']
    assert config['torch_dtype']=='bfloat16'
    layers=[config['num_hidden_layers']] if 'llama' in name else [21,22,21]
    assert sum(layers)==config['num_hidden_layers']
    kbytes=[n*hd*config['num_key_value_heads']*2*2 for n in layers]
    digest_rows=[hashlib.sha256() for _ in range(10)];ids_seen=set();roles=set();templates=[]
    ri_counts=[0]*10;stage_extra=[[] for _ in range(stages)]
    for i,line in enumerate(lines):
        flow=json.loads(line);assert flow['workflow']==i and len(flow['stages'])==stages and len(flow['runs'])==10
        assert all(len(v)==1 for v in flow['stages']) and len(flow['agents'])==stages
        for agent,ids in flow['agents'].items():
            assert agent not in roles and len(ids)==fixed
            roles.add(agent);templates.append(ids)
        for ri,seq in enumerate(flow['runs']):
            assert len(seq)==stages
            for j,step in enumerate(seq):
                role=step['agent'];assert flow['stages'][j]==[role] and len(step['suffix'])==dynamic
                prompt=flow['agents'][role]+step['suffix'];sha=token_sha(prompt)
                assert sha not in ids_seen;ids_seen.add(sha)
                digest_rows[ri].update(f'{i}/{j}/{role}/{sha}\n'.encode());ri_counts[ri]+=1
                if ri==1:stage_extra[j].append(prompt)
    total=lanes*stages;assert len(roles)==total and len(ids_seen)==desc['requests']==total*10
    assert ri_counts==[total]*10
    unique_fixed=unique_keys(templates);held=templates.copy();cumulative=[]
    for j in range(stages):
        held.extend(stage_extra[j])
        stage=unique_keys(held)+(j+1)*lanes*(new-1)
        cumulative.append(stage)
    assert cumulative[-1]==unique_fixed+total*(dynamic+new-1)
    full=cumulative[-1];per_slot_required=[b*full for b in kbytes]
    common_host_integer=math.ceil(max(per_slot_required)/1e9)
    pins=[1<<(((common_host_integer*10**9)//b*b)-1).bit_length() for b in kbytes]
    # This is a reference cap for memory estimates only; it is not a running Qwen server.
    per_rank_dev=32768 if len(layers)==1 else 10240
    worst_active=fixed+dynamic+new
    practical_admission=16 if len(layers)==1 else 6 if fixed==512 else 4
    return dict(profile=desc,model=model,source_path=str(f.relative_to(ROOT)),decompressed_sha256=digest(text),
        full_prompt_digest_calibration_round0=digest_rows[0].hexdigest(),full_prompt_digest_heldout_round1=digest_rows[1].hexdigest(),
        full_prompt_overlap_across_all_rounds=0,distinct_global_roles=total,unique_complete_request_prompts_all_rounds=len(ids_seen),
        formal=dict(steps=stages,independent_http_lanes=lanes,formal_generated_requests=total,generated_tokens=total*new,
              separate_round0_requests_1_token_each=total,template_warmup_1_token_calls=2*total,isolated_training_realized=False),
        host=dict(bytes_per_kv_position_by_rank=kbytes,template_unique_positions=unique_fixed,
            unique_positions_by_heldout_stage_including_static=cumulative,retained_complete_positions=full,
            retained_required_decimal_gb_by_rank=[v/1e9 for v in per_slot_required],
            required_uniform_integer_decimal_gb_per_rank=common_host_integer,
            uniform_pool_slots_by_rank=[(common_host_integer*10**9)//b for b in kbytes],
            current_allocator_pinned_gib_per_rank=[v//2**30 for v in pins],
            aggregate_pinned_gib=sum(pins)//2**30,exceeds_current_container_alone=sum(pins)>int(Path('/sys/fs/cgroup/memory.max').read_text())),
        device=dict(reference_slots_each=per_rank_dev,logical_tokens_per_maximally_long_request=worst_active,
            all_http_lanes_resident_worst_case_slots_each=lanes*worst_active,
            all_lanes_device_decimal_gb_per_rank=[lanes*worst_active*b/1e9 for b in kbytes],
            reference_budget_subtract_all_lanes_each=per_rank_dev-lanes*worst_active,
            reference_budget_before_precision_kernel_and_prefill_overhead=True,
            candidate_limited_admission_for_arithmetic_only=practical_admission,
            active_reserved_slots_each=practical_admission*worst_active,
            prefix_headroom_at_candidate_admission_slots_each=per_rank_dev-practical_admission*worst_active),
        schedule_cpu=asyncio.run(schedule_check(lanes,stages)),fig5_hardware_result='unmeasured here')


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--profiles',nargs='+',choices=NAMES,default=NAMES[:3])
    p.add_argument('--out',type=Path,default=HERE/'capacity.json');args=p.parse_args()
    values={n:profile(n,read(DATA/'manifest.json')) for n in args.profiles}
    result=dict(cgroup_limit_bytes=int(Path('/sys/fs/cgroup/memory.max').read_text()),qwen_measured_fig4=pp_evidence(),profiles=values)
    args.out.write_text(json.dumps(result,indent=2)+'\n')
    for n,v in values.items():print(n,v['formal'],v['host'],v['device'])


if __name__=='__main__':main()
