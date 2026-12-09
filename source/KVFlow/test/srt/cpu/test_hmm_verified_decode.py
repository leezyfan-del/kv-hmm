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

    def test_fast_reference_draft_exact_equivalence(self):
        from collections import deque
        from sglang.srt.hmm_shadow.reference_draft import ReferenceDraft, filter_repetition

        class NaiveReferenceDraft:
            def __init__(self, prompt):
                self.tokens = []
                self.positions = {}
                self.seen_output = 0
                self.repetitive = 0.02
                self.next_guess = None
                for tok in prompt[-8192:]:
                    self._append(tok)

            def _append(self, tok):
                if self.tokens:
                    pair = (self.tokens[-1], tok)
                    matches = self.positions.get(pair)
                    if matches is None:
                        matches = self.positions[pair] = deque(maxlen=8)
                    matches.append(len(self.tokens))
                self.tokens.append(tok)

            def block(self, width):
                tokens = self.tokens
                if len(tokens) < 2:
                    return []
                last = len(tokens) - 1
                best, best_len = 0, 0
                for pos in reversed(self.positions.get((tokens[-2], tokens[-1]), ())):
                    if pos == last:
                        continue
                    matched = 2
                    while matched < min(pos + 1, 32) and tokens[pos - matched] == tokens[last - matched]:
                        matched += 1
                    if matched > best_len:
                        best, best_len = pos, matched
                if not best_len:
                    return []
                distance = last - best
                return [tokens[best + 1 + (i % distance)] for i in range(width)]

            def update(self, outputs):
                for tok in outputs[self.seen_output:]:
                    match = None if self.next_guess is None else tok == self.next_guess
                    self.repetitive = filter_repetition(self.repetitive, match)
                    self._append(tok)
                    cand = self.block(1)
                    self.next_guess = cand[0] if cand else None
                self.seen_output = len(outputs)

        long_prompt = ([10, 20, 30, 40, 50, 60] * 1500)[:8500]
        large_id_prompt = [2_200_000, 2_200_001, 2_200_002, 2_200_003, 2_200_000, 2_200_001]
        for prompt, outputs in [
            ([], [5, 6, 5, 6, 5, 6, 5, 6, 7]),
            ([8, 9, 1, 2, 3, 4, 5, 6] * 5, [1, 2, 3, 4, 5, 6, 1, 2, 99, 8, 9, 1, 2]),
            (long_prompt, [10, 20, 30, 40, 50, 60] * 4 + [77, 10, 20, 30]),
            (long_prompt, [10, 20, 30, 40, 50, 60] * 4 + [77, 10, 20, 30]),  # repeat hits LRU cache
            (large_id_prompt, [2_200_002, 2_200_003, 2_200_000, 2_200_001]),
        ]:
            fast = ReferenceDraft(prompt)
            naive = NaiveReferenceDraft(prompt)
            self.assertEqual(fast.tokens, naive.tokens)
            for step in range(1, len(outputs) + 1):
                prefix = outputs[:step]
                fast.update(prefix)
                naive.update(prefix)
                self.assertAlmostEqual(fast.repetitive, naive.repetitive, places=12)
                self.assertEqual(fast.next_guess, naive.next_guess)
                self.assertEqual(fast.block(15), naive.block(15))

    def test_batched_verified_decode_mixed_and_accounting(self):
        def make_req(idx, initial, terminal=()):
            return NS(
                output_ids=initial.copy(),
                origin_input_ids=[10, 11, 12],
                stream=False,
                grammar=None,
                lora_id=None,
                to_abort=False,
                req_pool_idx=idx,
                tokenizer=None,
                return_hidden_states=False,
                multimodal_inputs=None,
                input_embeds=None,
                eos_token_ids=set(terminal),
                vocab_size=32,
                sampling_params=NS(
                    ignore_eos=False,
                    max_new_tokens=20,
                    min_new_tokens=0,
                    stop_strs=[],
                    stop_token_ids=None,
                    logit_bias=None,
                    frequency_penalty=0,
                    repetition_penalty=1,
                    presence_penalty=0,
                ),
            )

        # req 0: periodic [2, 3] -> width 3 draft [2, 3, 2], full accept (extra=3, final=3)
        # req 1: periodic [4, 5] -> width 3 draft [4, 5, 4], hits EOS=9 at step 2 (extra=1, final=9)
        # req 2: non-periodic [1, 2, 7] -> empty draft (c_2=0), 1 native step (extra=0, final=6)
        # req 3: periodic [6, 7] -> width 3 draft [6, 7, 6], low margin on row 0 -> fallback (extra=0, final=8)
        reqs = [
            make_req(0, [2, 3, 2, 3]),
            make_req(1, [4, 5, 4, 5], terminal=[9]),
            make_req(2, [1, 2, 7]),
            make_req(3, [6, 7, 6, 7]),
        ]
        page_table = torch.zeros(4, 16, dtype=torch.int32)
        pool = NS(
            req_to_token=page_table,
            size=4,
            write=lambda indices, values: page_table.__setitem__(indices, values),
        )
        allocated = torch.arange(100, 109, dtype=torch.int64)
        freed = []
        allocator = NS(
            alloc=lambda n: allocated[:n],
            free=lambda t: freed.extend(t.tolist()),
            available_size=lambda: 1000,
        )
        fields = (
            "input_ids orig_seq_lens seq_lens seq_lens_cpu seq_lens_sum "
            "out_cache_loc req_pool_indices lora_ids skip_cuda_graph"
        ).split()
        worker = make_dataclass("Worker", fields)(
            torch.tensor([3, 5, 7, 7]),
            torch.tensor([7, 8, 6, 9]),
            torch.tensor([7, 8, 6, 9]),
            torch.tensor([7, 8, 6, 9]),
            30,
            torch.tensor([50, 51, 52, 53]),
            torch.tensor([0, 1, 2, 3]),
            [None] * 4,
            False,
        )
        batch = NS(
            reqs=reqs,
            forward_mode=NS(is_decode=lambda: True),
            device="cpu",
            return_logprob=False,
            sampling_info=NS(is_all_greedy=True, has_custom_logit_processor=False),
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=allocator,
            seq_lens_sum=30,
            seq_lens=worker.seq_lens,
            orig_seq_lens=worker.orig_seq_lens,
        )

        # Total rows = 4 (req0:4, req1:4, req2:1, req3:4 => 13 rows)
        row_targets = [
            2, 3, 2, 3,  # req 0: all 3 match -> output [2, 3, 2, 3]
            4, 9, 5, 4,  # req 1: first matches 4, second is EOS 9 -> output [4, 9]
            6,           # req 2: undrafted -> [6]
            8, 7, 6, 7,  # req 3: low margin at row 0 -> fallback [8]
        ]
        row_margins = [
            3.0, 3.0, 3.0, 3.0,
            3.0, 3.0, 3.0, 3.0,
            0.1,
            0.2, 3.0, 3.0, 3.0,
        ]

        def forward(w, skip_sample):
            self.assertTrue(skip_sample)
            self.assertTrue(w.skip_cuda_graph)
            self.assertEqual(w.input_ids.tolist(), [3, 2, 3, 2, 5, 4, 5, 4, 7, 7, 6, 7, 6])
            self.assertEqual(w.req_pool_indices.tolist(), [0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 3, 3, 3])
            self.assertEqual(w.seq_lens.tolist(), [7, 8, 9, 10, 8, 9, 10, 11, 6, 9, 10, 11, 12])
            self.assertEqual(w.seq_lens_sum, sum(w.seq_lens.tolist()))
            self.assertEqual(w.out_cache_loc.tolist(), [50, 100, 101, 102, 51, 103, 104, 105, 52, 53, 106, 107, 108])
            logits = torch.zeros(len(row_targets), 16)
            for row_idx, (tok, margin) in enumerate(zip(row_targets, row_margins)):
                logits[row_idx, tok] = margin
            return NS(next_token_logits=logits), None, False

        sched = NS(
            tp_worker=NS(forward_batch_generation=forward),
            num_generated_tokens=0,
            decode_token_count=0,
        )
        verifier = VerifiedDecode(3, "period", refresh=False, max_rows=32)
        logits, final_tokens, graph = verifier.run(sched, batch, worker)
        self.assertFalse(graph)
        self.assertEqual(final_tokens.tolist(), [3, 9, 6, 8])
        # Extra tokens already appended; final token is returned for process_batch_result_decode.
        self.assertEqual(reqs[0].output_ids, [2, 3, 2, 3, 2, 3, 2])
        self.assertEqual(reqs[1].output_ids, [4, 5, 4, 5, 4])
        self.assertEqual(reqs[2].output_ids, [1, 2, 7])
        self.assertEqual(reqs[3].output_ids, [6, 7, 6, 7])
        # req 0 +3, req 1 +1, req 2 +0, req 3 +0 => total_extra = 4
        self.assertEqual(batch.seq_lens.tolist(), [10, 9, 6, 9])
        self.assertEqual(batch.orig_seq_lens.tolist(), [10, 9, 6, 9])
        self.assertEqual(batch.seq_lens_sum, 34)
        self.assertEqual(sched.num_generated_tokens, 4)
        self.assertEqual(sched.decode_token_count, 4)
        # Uncommitted slots: req0 none; req1 104,105; req2 none; req3 106,107,108
        self.assertEqual(freed, [104, 105, 106, 107, 108])
        self.assertEqual(page_table[0, 7:10].tolist(), [100, 101, 102])
        self.assertEqual(page_table[1, 8:11].tolist(), [103, 0, 0])
        self.assertEqual(page_table[3, 9:12].tolist(), [0, 0, 0])
        self.assertEqual(verifier.stats["batched_verified_batches"], 1)
        self.assertEqual(verifier.stats["proposed_tokens"], 9)
        self.assertEqual(verifier.stats["extra_tokens"], 4)
        self.assertEqual(verifier.stats["serial_rechecks"], 1)

    def test_batched_verified_decode_respects_max_rows_and_kv_headroom(self):
        def make_req(idx):
            return NS(
                output_ids=[2, 3, 2, 3],
                origin_input_ids=[1],
                stream=False,
                grammar=None,
                lora_id=None,
                to_abort=False,
                req_pool_idx=idx,
                tokenizer=None,
                return_hidden_states=False,
                multimodal_inputs=None,
                input_embeds=None,
                eos_token_ids=set(),
                vocab_size=32,
                sampling_params=NS(
                    ignore_eos=False,
                    max_new_tokens=32,
                    min_new_tokens=0,
                    stop_strs=[],
                    stop_token_ids=None,
                    logit_bias=None,
                    frequency_penalty=0,
                    repetition_penalty=1,
                    presence_penalty=0,
                ),
            )

        page_table = torch.zeros(3, 32, dtype=torch.int32)
        pool = NS(req_to_token=page_table, size=3)

        # Case 1: max_rows=10 with bs=3 => row_budget=7, each wants 6 => shrunk to <=7 total (2 or 3 each)
        batch1 = NS(
            reqs=[make_req(0), make_req(1), make_req(2)],
            forward_mode=NS(is_decode=lambda: True),
            return_logprob=False,
            sampling_info=NS(is_all_greedy=True, has_custom_logit_processor=False),
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=NS(available_size=lambda: 1000),
            seq_lens=torch.tensor([5, 5, 5]),
        )
        drafts1, _ = VerifiedDecode(6, "period", max_rows=10).propose_batch(batch1)
        self.assertEqual(sum(len(d) for d in drafts1), 7)
        self.assertTrue(all(len(d) >= 2 for d in drafts1))

        # Case 2: tight KV headroom (available_size=262 with reserve 256 => slot_budget=6 < row_budget)
        batch2 = NS(
            reqs=[make_req(0), make_req(1), make_req(2)],
            forward_mode=NS(is_decode=lambda: True),
            return_logprob=False,
            sampling_info=NS(is_all_greedy=True, has_custom_logit_processor=False),
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=NS(available_size=lambda: 262),
            seq_lens=torch.tensor([5, 5, 5]),
        )
        drafts2, _ = VerifiedDecode(6, "period", max_rows=512).propose_batch(batch2)
        self.assertEqual([len(d) for d in drafts2], [2, 2, 2])

        # Case 3: exhausted headroom (available_size=256 => slot_budget=0 => None)
        batch3 = NS(
            reqs=[make_req(0), make_req(1), make_req(2)],
            forward_mode=NS(is_decode=lambda: True),
            return_logprob=False,
            sampling_info=NS(is_all_greedy=True, has_custom_logit_processor=False),
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=NS(available_size=lambda: 256),
            seq_lens=torch.tensor([5, 5, 5]),
        )
        self.assertIsNone(VerifiedDecode(6, "period", max_rows=512).propose_batch(batch3))

        # Case 4: raw free slots < draft, but tree_cache.evictable_size provides headroom
        evicted_requested = []
        avail_box = [4]

        def mock_evict(n):
            evicted_requested.append(n)
            avail_box[0] += n

        def mock_alloc(n):
            if avail_box[0] < n:
                return None
            avail_box[0] -= n
            return torch.arange(10, 10 + n, dtype=torch.int64)

        mock_tree = NS(evictable_size=lambda: 300, evict=mock_evict)
        batch4 = NS(
            reqs=[make_req(0), make_req(1), make_req(2)],
            forward_mode=NS(is_decode=lambda: True),
            device="cpu",
            return_logprob=False,
            sampling_info=NS(is_all_greedy=True, has_custom_logit_processor=False),
            req_to_token_pool=NS(
                req_to_token=torch.zeros(3, 32, dtype=torch.int32),
                size=3,
                write=lambda idx, val: None,
            ),
            tree_cache=mock_tree,
            token_to_kv_pool_allocator=NS(available_size=lambda: avail_box[0], alloc=mock_alloc, free=lambda t: None),
            seq_lens=torch.tensor([5, 5, 5]),
        )
        v4 = VerifiedDecode(4, "period", max_rows=512)
        drafts4, old_lens4 = v4.propose_batch(batch4)
        self.assertEqual([len(d) for d in drafts4], [4, 4, 4])
        worker4 = make_dataclass(
            "W4",
            "input_ids orig_seq_lens seq_lens seq_lens_cpu seq_lens_sum out_cache_loc req_pool_indices lora_ids".split(),
        )(
            torch.tensor([3, 3, 3]),
            torch.tensor([5, 5, 5]),
            torch.tensor([5, 5, 5]),
            torch.tensor([5, 5, 5]),
            15,
            torch.tensor([1, 2, 3]),
            torch.tensor([0, 1, 2]),
            [None, None, None],
        )
        tx4, _ = v4.reserve_batch(batch4, worker4, drafts4, old_lens4)
        self.assertEqual(evicted_requested, [8])  # 12 - 4 = 8 evicted before alloc(12)
        self.assertEqual(tx4.slots.numel(), 12)
