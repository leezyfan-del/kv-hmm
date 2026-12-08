"""Exercise causal drafting, target mismatch and temporary KV ownership without a GPU."""
import unittest
from dataclasses import make_dataclass
from types import SimpleNamespace as NS

import torch
from sglang.srt.hmm_shadow.verified_decode import RepetitionFilter, VerifiedDecode, suffix_period, verified_prefix


class TestVerifiedDecode(unittest.TestCase):
    def test_request_local_reference(self):
        from sglang.srt.hmm_shadow.reference_draft import ReferenceDraft

        prompt = [8,9,1,2,3,4,5,6,8,7]
        a = ReferenceDraft(prompt)
        b = ReferenceDraft(prompt)
        a.update([1,2])
        self.assertEqual(a.block(3), [3,4,5])
        a.update([1,2,3,4,5])
        for i in range(1,6):
            b.update([1,2,3,4,5][:i])
        self.assertEqual(a.repetitive,b.repetitive)
        self.assertEqual(a.block(1),[6])
        independent = ReferenceDraft([91,92])
        independent.update([1,2])
        self.assertEqual(independent.block(1),[])
        c = ReferenceDraft([])
        c.update([2,3,2,3])
        self.assertEqual(c.block(5),[2,3,2,3,2])

    def test_causal_filter(self):
        tokens = [1, 3, 1, 3, 1, 3, 1, 3, 1, 3]
        online = RepetitionFilter()
        for i in range(len(tokens)):
            online.update(tokens[:i+1])
        block = RepetitionFilter()
        block.update(tokens)
        self.assertEqual(online.repetitive, block.repetitive)
        self.assertGreater(block.repetitive, 0.8)
        self.assertEqual(suffix_period(tokens, len(tokens)), [1,3])
        block.update(tokens + [4, 8, 1, 9])
        self.assertLess(block.repetitive, 0.8)

    def test_target_rejects_and_stops(self):
        self.assertEqual(verified_prefix([1,2,3], [1,9,3,4], [2]*4, set()), [1,9])
        self.assertEqual(verified_prefix([1,2,3], [1,2,3,4], [2]*4, {2}), [1,2])
        self.assertEqual(verified_prefix([1], [1,2], [0.01,2], set()), [])
        self.assertEqual(verified_prefix([1], [1,2], [2,0.01], set()), [1])

    def test_refresh_rolls_back_private_suffix(self):
        # Three emitted IDs and two prompt IDs; the last emitted ID is the
        # native decode input. A replay of position 3 corrects output index 2.
        worker = make_dataclass("W","input_ids seq_lens orig_seq_lens seq_lens_cpu seq_lens_sum out_cache_loc".split())(
            torch.tensor([5]),torch.tensor([5]),torch.tensor([5]),torch.tensor([5]),5,torch.tensor([19]))
        table = torch.tensor([[2,6,9,13,19,0]],dtype=torch.int32)
        req = NS(req_pool_idx=0,verify_dirty_start=2,origin_input_ids=[10,11],output_ids=[3,4,5])
        freed = []
        batch = NS(forward_mode=NS(is_decode=lambda:True),reqs=[req],req_to_token_pool=NS(req_to_token=table),
                   seq_lens=worker.seq_lens,orig_seq_lens=worker.orig_seq_lens,seq_lens_sum=5,out_cache_loc=worker.out_cache_loc,
                   token_to_kv_pool_allocator=NS(free=lambda t:freed.extend(t.tolist())))
        positions = []
        def forward(w):
            positions.append((w.seq_lens_sum,w.input_ids.item(),w.out_cache_loc.item()))
            k = {3:4,4:8,5:7}[w.seq_lens_sum]
            return NS(next_token_logits=torch.zeros(1,10)),torch.tensor([k]),False
        sched=NS(tp_worker=NS(forward_batch_generation=forward),num_generated_tokens=3,decode_token_count=3)
        verifier=VerifiedDecode(7,"reference",True)
        result=verifier.serial(sched,batch,worker)
        self.assertEqual(positions,[(5,5,19),(3,3,9),(4,4,13)])
        self.assertEqual(result[1].item(),8)
        self.assertEqual(req.output_ids,[3,4])
        self.assertEqual(freed,[19])
        self.assertEqual(table.tolist(),[[2,6,9,13,0,0]])
        self.assertEqual((batch.seq_lens_sum,sched.num_generated_tokens),(4,2))
        self.assertIsNone(req.verify_dirty_start)

    def test_slots_and_positions(self):
        for target, margin, terminal, extra, final in [
                ([2,3,2,3], 3, [], 3, 3), ([2,6,8,8], 3, [], 1, 6),
                ([2,3,2,3], 3, [2], 0, 2), ([2,3,2,3], 0.25, [], 0, None)]:
            with self.subTest(target=target, terminal=terminal, margin=margin):
                initial = [2,3,2,3]
                page_table = torch.zeros(1,12,dtype=torch.int32)
                # Virtual rows share one admitted request.
                pool = NS(req_to_token=page_table, size=1, write=lambda indices, values:page_table.__setitem__(indices, values))
                slots = torch.tensor([42,43,44]); freed = []
                allocator = NS(alloc=lambda n:slots[:n], free=lambda t: freed.extend(t.tolist()))
                req = NS(output_ids=initial.copy(), stream=False, grammar=None, lora_id=None, to_abort=False,
                         req_pool_idx=0, tokenizer=None, return_hidden_states=False, multimodal_inputs=None,
                         input_embeds=None, eos_token_ids=set(terminal),
                         sampling_params=NS(ignore_eos=False,max_new_tokens=20,min_new_tokens=0,
                         stop_strs=[],stop_token_ids=None,logit_bias=None,frequency_penalty=0,
                         repetition_penalty=1,presence_penalty=0))
                fields = 'input_ids orig_seq_lens seq_lens seq_lens_cpu seq_lens_sum out_cache_loc req_pool_indices lora_ids'.split()
                worker = make_dataclass("Worker",fields)(torch.tensor([3]),torch.tensor([7]),torch.tensor([7]),
                                   torch.tensor([7]),7,torch.tensor([41]),torch.tensor([0]),[None])
                batch = NS(reqs=[req],forward_mode=NS(is_decode=lambda:True), device="cpu",
                           return_logprob=False,sampling_info=NS(is_all_greedy=True,has_custom_logit_processor=False),
                           req_to_token_pool=pool,token_to_kv_pool_allocator=allocator,
                           seq_lens_sum=7,seq_lens=worker.seq_lens,orig_seq_lens=worker.orig_seq_lens)
                def forward(w,skip_sample):
                    self.assertTrue(skip_sample)
                    self.assertEqual(w.input_ids.tolist(), [3,2,3,2])
                    self.assertEqual(w.req_pool_indices.tolist(), [0]*4)
                    self.assertEqual(w.seq_lens.tolist(), [7,8,9,10])
                    self.assertEqual(w.seq_lens_sum, 34)
                    self.assertEqual(w.out_cache_loc.tolist(), [41,42,43,44])
                    logits = torch.zeros(4,10)
                    logits[range(4),target] = margin
                    return NS(next_token_logits=logits),None,False
                sched = NS(tp_worker=NS(forward_batch_generation=forward),num_generated_tokens=0,decode_token_count=0)
                result = VerifiedDecode(3,"period").run(sched,batch,worker)
                self.assertEqual(result[1].item() if result else None,final)
                self.assertEqual(len(req.output_ids),len(initial)+extra)
                self.assertEqual(batch.seq_lens.item(),7+extra)
                self.assertEqual(batch.orig_seq_lens.item(),7+extra)
                self.assertEqual(freed,slots[extra:].tolist())
                self.assertEqual(page_table[0,7:10].tolist(),slots[:extra].tolist()+[0]*(3-extra))
