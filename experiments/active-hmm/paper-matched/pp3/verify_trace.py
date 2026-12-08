"""Dry-run independent per-stage HMM admissions on both archived branch variants."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

here=Path(__file__).resolve().parent
root=here.parents[3]
sys.path[:0]=[str(here.parent/'fig4'),str(root/'runtime/kvflow-hmm-pp3/python')]
from run import load_profile
from sglang.srt.hmm_shadow.cache_policy import HMMCachePolicy


class Manager:
    def update_agent_timestep(self, distances, groups):
        self.distances = dict(distances)


def inspect(branches):
    name=f'fig4-4096-32-b{branches}'
    spec,agents,_,rounds,source_sha=load_profile(name)
    model=here.parent/'fig4/training'/f'b{branches}.model.json'
    args=SimpleNamespace(enable_hierarchical_cache=True,enable_lora=False,dp_size=1,tp_size=1,
            pp_size=3,nnodes=1,max_running_requests=1,page_size=1,disable_overlap_schedule=True,
            speculative_algorithm=None,enable_mixed_chunk=False,enable_dp_attention=False,
            hmm_cache_batch_wait_ms=0,hmm_cache_host_lookahead=False,hicache_bulk_load=False,
            hicache_write_policy='write_through',enable_interrupt=False,disaggregation_mode='null',
            hicache_storage_backend=None,hmm_cache_model=str(model),hmm_cache_confidence=.6,
            hmm_cache_idle_seconds=60,hmm_cache_keep_tails=False,hmm_cache_prefix_lookahead=True)
    results=[]
    for rank in range(3):
        policy=HMMCachePolicy(args)
        scheduler=SimpleNamespace(agent_manager=Manager())
        def observe(agent,ids,owner,arrival):
            req=SimpleNamespace(agent_id=agent,input_embeds=None,multimodal_inputs=None,hmm_observation=None,
                    origin_input_ids=ids,hmm_next_agent=None,hmm_alternate_agent=None,hmm_retain_tokens=None)
            policy.observe(scheduler,req,owner,arrival=arrival)
            return req
        for role,tokens in agents.items():
            for _ in range(2):
                observe(role,tokens,None,0.)
        events=[]
        for ri,steps in enumerate(rounds):
            for si,(agent,ids,_) in enumerate(steps):
                req=observe(agent,ids,f'run-{ri}',float(ri*10+si))
                events.append(dict(role=agent,next=req.hmm_next_agent,alternate=req.hmm_alternate_agent,
                                   retained=req.hmm_retain_tokens,holding=dict(scheduler.agent_manager.distances)))
        results.append(events)
    assert results[0]==results[1]==results[2]
    events=results[0]
    return dict(profile=name,content_sha256=source_sha,model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                compared_stages=len(results),arrivals=len(events),
                equal_holdings_targets_retention_across_stages=True,
                confident_requested=sum(e['next'] is not None for e in events),
                bounded_admissions=sum(e['retained'] is not None for e in events),
                events_sha256=hashlib.sha256(json.dumps(events,sort_keys=True).encode()).hexdigest())

if __name__=='__main__':
    data=[inspect(b) for b in (1,2)]
    (here/'cpu-input-check.json').write_text(json.dumps(data,indent=2)+'\n')
    print(data)
