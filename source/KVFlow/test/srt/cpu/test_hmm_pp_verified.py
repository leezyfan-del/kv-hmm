"""Stage-local reservation and causal decision propagation at physical B1, using CPU buffers."""
from dataclasses import dataclass
from types import SimpleNamespace as NS
import unittest

import torch

from sglang.srt.hmm_shadow.pipeline import request_packet, verify_batch
from sglang.srt.hmm_shadow.verified_decode import VerifiedDecode


@dataclass
class Worker:
    input_ids: torch.Tensor
    seq_lens: torch.Tensor
    orig_seq_lens: torch.Tensor
    seq_lens_cpu: torch.Tensor
    seq_lens_sum: int
    out_cache_loc: torch.Tensor
    req_pool_indices: torch.Tensor
    lora_ids: list


def local(rank, shortage, eos, table_size=18):
    initial = [2,3,2,3]
    req = NS(output_ids=list(initial), stream=False, grammar=None, lora_id=None, to_abort=False,
             req_pool_idx=0, tokenizer=None, return_hidden_states=False, multimodal_inputs=None,
             input_embeds=None, eos_token_ids=set(eos),
             sampling_params=NS(ignore_eos=False,max_new_tokens=20,min_new_tokens=0,
             stop_strs=[],stop_token_ids=None,logit_bias=None,frequency_penalty=0,
             repetition_penalty=1,presence_penalty=0))
    table=torch.zeros(1,table_size,dtype=torch.int32)
    ids=torch.tensor([20+100*rank,21+100*rank,22+100*rank])
    table[0,:7] = rank+7
    released=[]
    pool=NS(size=1,req_to_token=table,write=lambda key,val:table.__setitem__(key,val))
    allocator=NS(alloc=lambda count:None if shortage else ids[:count],free=lambda v:released.extend(v.tolist()))
    batch=NS(reqs=[req],device="cpu",forward_mode=NS(is_decode=lambda:True),sampling_info=NS(
        is_all_greedy=True,has_custom_logit_processor=False),return_logprob=False,seq_lens=torch.tensor([7]),
        orig_seq_lens=torch.tensor([7]),seq_lens_sum=7,req_to_token_pool=pool,token_to_kv_pool_allocator=allocator)
    worker=Worker(torch.tensor([3]),torch.tensor([7]),torch.tensor([7]),torch.tensor([7]),7,torch.tensor([rank+7]),
                  torch.tensor([0]),[None])
    return batch,worker,table,ids,released


class TestPPVerified(unittest.TestCase):
    def run_ring(self, target, margin, expected, *, shortage=-1, eos=()):
        proxy=None
        states=[]
        calls=[]
        for rank in range(3):
            batch,worker,table,ids,released=local(rank,rank==shortage,eos)
            engine=VerifiedDecode(3,"period")
            draft=engine.propose(batch)
            self.assertEqual(draft,[2,3,2])  # Pool has exactly one physical row.
            batch.pp_verify_draft=draft
            def forward(w,skip_sample,received_pp_tensors):
                self.assertTrue(skip_sample)
                self.assertEqual(w.req_pool_indices.tolist(),[0]*4)
                self.assertEqual(w.seq_lens.tolist(),[7,8,9,10])
                self.assertEqual(w.input_ids.tolist(),[3,2,3,2])
                self.assertEqual(w.seq_lens_sum,34)
                calls.append(rank)
                if rank:
                    self.assertEqual(received_pp_tensors["hidden_states"].tolist(),[rank-1]*4)
                if rank<2:
                    return {"hidden_states":torch.full((4,),rank)},None,False
                logits=torch.zeros(4,11)
                logits[torch.arange(4),target]=margin
                return NS(next_token_logits=logits),None,False
            sched=NS(pp_group=NS(is_first_rank=rank==0,is_last_rank=rank==2,
                                 recv_tensor_dict=lambda **_:proxy),
                     attn_tp_group=None,tp_worker=NS(forward_batch_generation=forward),
                     num_generated_tokens=0,decode_token_count=0)
            proxy,payload,_=engine.run_stage(sched,batch,worker,draft)
            self.assertEqual(batch.reqs[0].output_ids,[2,3,2,3])
            self.assertEqual(batch.seq_lens_sum,7)
            states.append((engine,sched,batch,table,ids,released))
        self.assertEqual(calls,list(range(3 if shortage<0 else shortage)))
        self.assertEqual(payload.tolist(),expected or [-1])
        for rank,(engine,sched,batch,table,ids,released) in enumerate(states):
            final=engine.complete_stage(sched,batch,payload)
            self.assertEqual(final.tolist() if final is not None else [],expected[-1:])
            extra=max(0,len(expected)-1)
            self.assertEqual(batch.reqs[0].output_ids,[2,3,2,3]+expected[:-1])
            self.assertEqual(batch.seq_lens_sum,7+extra)
            self.assertEqual(batch.seq_lens.tolist(),[7+extra])
            self.assertEqual(sched.num_generated_tokens,extra)
            self.assertEqual(sched.decode_token_count,extra)
            self.assertEqual(table[0,:7].tolist(),[rank+7]*7)
            self.assertEqual(table[0,7:10].tolist(),ids[:extra].tolist()+[0]*(3-extra))
            self.assertEqual(released,ids[extra:].tolist() if shortage<0 or rank<shortage else [])

    def test_accept_mismatch_eos_and_low_margin(self):
        self.run_ring([2,3,2,3],3.,[2,3,2,3])
        self.run_ring([2,7,9,8],3.,[2,7])
        self.run_ring([2,3,2,3],3.,[2,3],eos=[3])
        self.run_ring([2,3,2,3],0.1,[])

    def test_each_stage_can_cancel(self):
        for rank in range(3):
            with self.subTest(rank=rank):
                self.run_ring([2,3,2,3],3.,[],shortage=rank)

    def test_context_limit_and_signature(self):
        b,*_=local(0,False,(),table_size=8)
        self.assertEqual(VerifiedDecode(16,"period").propose(b),[2])
        layout=(2,"request",7,None,4,3,None,None,None)
        verified=(*layout,"verify",(2,3,2))
        retry=(*layout,"retry",())
        self.assertEqual(request_packet([],verified,layout,is_decode=True),([],verified))
        self.assertEqual(request_packet([],layout,verified,is_decode=True),([],layout))
        verify_batch(1,verified,verified,layout)
        for bad in [(2,"request",8,*verified[3:]), (*layout,"verify",(2,4,2)),retry]:
            with self.assertRaises(RuntimeError):
                verify_batch(1,verified,bad,layout)

    def test_scheduler_ring_rechecks_same_prepared_slot(self):
        from concurrent.futures import ThreadPoolExecutor
        import queue
        from unittest.mock import patch
        from sglang.srt.managers import scheduler as sched_module
        from sglang.srt.hmm_shadow.pipeline import unpack_packet
        from sglang.srt.model_executor.forward_batch_info import ForwardMode

        request_queues=[queue.Queue() for _ in range(3)]
        data_queues=[queue.Queue() for _ in range(3)]

        def send_request(packet, rank, group, src, dst, **kwargs):
            self.assertEqual(rank,src)
            request_queues[dst].put(packet)

        def stage(rank):
            class Finished(Exception):
                pass

            ticks=[]
            prepared=[]
            accepted=[]
            forwarded=[]
            batch,worker,table,ids,freed=local(rank,False,())
            batch.forward_mode=ForwardMode.DECODE
            req=batch.reqs[0]
            req.rid,req.hmm_retain_tokens,req.hmm_next_agent="actual-request",None,None
            batch.return_logprob=False
            engine=VerifiedDecode(3,"period")

            def recv():
                if len(ticks)==9:
                    raise Finished
                ticks.append(len(ticks))
                if rank==0:
                    return []
                pkt=request_queues[rank].get(timeout=10)
                requests,sched.hmm_pp_expected=unpack_packet(pkt)
                return requests

            def next_batch():
                if ticks[-1] == 0:
                    prepared.append(batch.out_cache_loc if hasattr(batch,"out_cache_loc") else worker.out_cache_loc)
                    return batch
                return None

            def run_target(w,skip_sample,received_pp_tensors):
                forwarded.append(len(w.seq_lens))
                if rank<2:
                    return {"hidden_states":torch.ones(4,3)},None,False
                return NS(next_token_logits=torch.zeros(4,12)),None,False

            def forward(b):
                if b.pp_verify_draft:
                    data,out,graph=engine.run_stage(sched,b,worker,b.pp_verify_draft)
                else:
                    if rank:
                        recv_data=sched.pp_group.recv_tensor_dict()
                        self.assertEqual(tuple(recv_data["hidden_states"].shape),(1,3))
                    forwarded.append(1)
                    data={"hidden_states":torch.ones(1,3)} if rank<2 else None
                    out=torch.tensor([7]) if rank==2 else None
                    graph=False
                return NS(bid=47,can_run_cuda_graph=graph,next_token_ids=out,pp_hidden_states_proxy_tensors=data)

            def process(b,r):
                accepted.append(r.next_token_ids.tolist())
                self.assertIs(b,batch)
                self.assertEqual(b.seq_lens_sum,7)
                self.assertEqual(b.reqs[0].output_ids,[2,3,2,3])

            pp=NS(is_first_rank=rank==0,is_last_rank=rank==2,
                  recv_tensor_dict=lambda **_:data_queues[rank].get(timeout=10),
                  send_tensor_dict=lambda packet,**_:data_queues[(rank+1)%3].put(packet))
            sched=NS(pp_size=3,pp_rank=rank,tp_size=1,attn_dp_rank=0,attn_tp_rank=0,attn_tp_size=1,
                     world_group=NS(device_group=None),pp_group=pp,attn_tp_group=None,hmm_pp_guard=True,
                     verified_decode=engine,recv_requests=recv,process_input_requests=lambda requests:None,
                     get_next_batch_to_run=next_batch,run_batch=forward,process_batch_result=process,
                     tp_worker=NS(forward_batch_generation=run_target),num_generated_tokens=0,decode_token_count=0,
                     self_check_during_idle=lambda:None)
            with self.assertRaises(Finished):
                sched_module.Scheduler.event_loop_pp(sched)
            self.assertEqual(len(prepared),1)
            self.assertEqual(forwarded,[4,1])
            self.assertEqual(accepted,[[7]])
            self.assertEqual(freed,ids.tolist())
            self.assertEqual(table[0,6].item(),rank+7)
        with patch.object(sched_module,"point_to_point_pyobj",send_request),ThreadPoolExecutor(3) as pool:
            results=[pool.submit(stage,r) for r in range(3)]
            for result in results:
                result.result(timeout=20)
