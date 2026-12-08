"""Causal periodic-suffix drafts checked by the target model in one decode batch."""
from collections import Counter
from dataclasses import dataclass, replace

import torch

from .lag_draft import LagDraft
from .reference_draft import ReferenceDraft, filter_repetition


def suffix_period(tokens, end):
    for length in range(1, min(8, end // 2) + 1):
        if tokens[end - length:end] == tokens[end - 2 * length:end - length]:
            return tokens[end - length:end]
    return []


class RepetitionFilter:
    """Forward filter for free and repetitive generation, with fixed Bernoulli emissions."""
    def __init__(self):
        self.observed = 0
        self.repetitive = 0.02

    def update(self, tokens):
        for i in range(max(1, self.observed), len(tokens)):
            cycle = suffix_period(tokens, i)
            expected = cycle[0] if cycle else tokens[i - 1]
            self.repetitive = filter_repetition(self.repetitive, tokens[i] == expected)
        self.observed = len(tokens)


def verified_prefix(draft, target, margins, terminal):
    """Each returned token has a confident target argmax under its accepted prefix."""
    output = []
    for i, (token, margin) in enumerate(zip(target, margins, strict=True)):
        if not margin >= 1.0:
            break
        output.append(token)
        if token in terminal or i == len(draft) or token != draft[i]:
            break
    return output


class VerifiedDecode:
    def __init__(self, width, gate, refresh=False):
        self.width = width
        self.gate = gate
        self.refresh = refresh
        self.stats = Counter()

    def propose(self, batch):
        if not batch.forward_mode.is_decode() or len(batch.reqs) != 1:
            return None
        req = batch.reqs[0]
        params = req.sampling_params
        if (not batch.sampling_info.is_all_greedy or batch.return_logprob or req.return_hidden_states
                or req.stream or req.grammar is not None or req.to_abort or req.lora_id
                or req.input_embeds is not None or req.multimodal_inputs or params.min_new_tokens
                or params.stop_strs or params.logit_bias or params.frequency_penalty
                or params.presence_penalty or params.repetition_penalty != 1
                or batch.sampling_info.has_custom_logit_processor):
            return None
        tokens = req.output_ids
        count = min(self.width, params.max_new_tokens - len(tokens) - 1,
                    batch.req_to_token_pool.req_to_token.shape[1] - batch.seq_lens_sum)
        if count < 1:
            return None
        if self.gate == "adaptive":
            lag_filter = getattr(req, "lag_draft", None)
            if lag_filter is None:
                lag_filter = req.lag_draft = LagDraft(req.vocab_size)
            lag_filter.update(tokens)
            draft = lag_filter.block(count)
            if draft:
                self.stats["lag_proposals"] += 1
                return draft
        if self.gate in ("reference", "adaptive"):
            history = getattr(req, "reference_draft", None)
            if history is None:
                history = req.reference_draft = ReferenceDraft(req.origin_input_ids)
            history.update(tokens)
            if history.repetitive < 0.8:
                return None
            draft = history.block(count)
            if draft and self.gate == "adaptive":
                self.stats["reference_proposals"] += 1
        else:
            if self.gate == "hmm":
                state = getattr(req, "repetition_filter", None)
                if state is None:
                    state = req.repetition_filter = RepetitionFilter()
                state.update(tokens)
                if state.repetitive < 0.80:
                    return None
            period = suffix_period(tokens, len(tokens))
            draft = ((period * ((count + len(period) - 1) // len(period)))[:count]
                     if period else [])
        return draft

    def reserve(self, batch, worker, draft):
        count = len(draft)
        slots = batch.token_to_kv_pool_allocator.alloc(count)
        if slots is None:
            self.stats["no_free_slots"] += 1
            return None
        tx = VerificationSlots(batch, slots, batch.seq_lens_sum)
        try:
            return tx, tx.expand(worker, draft)
        except BaseException:
            tx.release(0)
            raise

    def select(self, req, logits, draft):
        top = logits.next_token_logits.topk(2, dim=-1)
        target = top.indices[:, 0].tolist()
        margins = (top.values[:, 0] - top.values[:, 1]).tolist()
        terminal = set()
        params = req.sampling_params
        if not params.ignore_eos:
            terminal.update(params.stop_token_ids or ())
            terminal.update(req.eos_token_ids or ())
            if req.tokenizer is not None:
                terminal.add(req.tokenizer.eos_token_id)
                terminal.update(req.tokenizer.additional_stop_token_ids or ())
        self.stats["verified_batches"] += 1
        self.stats["proposed_tokens"] += len(draft)
        return verified_prefix(draft, target, margins, terminal)

    def finish(self, scheduler, batch, tx, output):
        extra = max(0, len(output) - 1)
        if tx is not None:
            tx.release(extra)
        elif output:
            raise RuntimeError("PP accepted tokens without stage-local KV reservation")
        if not output:
            self.stats["serial_rechecks"] += 1
            return
        if extra:
            batch.reqs[0].output_ids.extend(output[:-1])
            batch.seq_lens.add_(extra)
            batch.orig_seq_lens.add_(extra)
            batch.seq_lens_sum += extra
            scheduler.num_generated_tokens += extra
            scheduler.decode_token_count += extra
        self.stats["extra_tokens"] += extra

    def run(self, scheduler, batch, worker):
        draft = self.propose(batch)
        if not draft:
            return None
        reserved = self.reserve(batch, worker, draft)
        if reserved is None:
            return None
        tx, verification = reserved
        try:
            logits, _, graph = scheduler.tp_worker.forward_batch_generation(verification, skip_sample=True)
            output = self.select(batch.reqs[0], logits, draft)
        except BaseException:
            tx.release(0)
            raise
        if self.refresh and output and getattr(batch.reqs[0], "verify_dirty_start", None) is None:
            batch.reqs[0].verify_dirty_start = tx.old_len - 1
        self.finish(scheduler, batch, tx, output)
        if output:
            return logits, torch.tensor(output[-1:], dtype=torch.int64, device=batch.device), graph
        return None

    def serial(self, scheduler, batch, worker):
        """Resolve an ambiguous scalar decision against native B=1 prefix KV."""
        target = scheduler.tp_worker
        result = target.forward_batch_generation(worker)
        if not self.refresh or not batch.forward_mode.is_decode() or len(batch.reqs) != 1:
            return result
        req = batch.reqs[0]
        start = getattr(req, "verify_dirty_start", None)
        if start is None:
            return result
        logits = result[0].next_token_logits
        best = logits.topk(2, dim=-1).values
        if (best[0, 0] - best[0, 1]).item() >= 1.0:
            return result

        # Reconstruct just this request's tentative suffix in the original
        # one-row order, using exactly its assigned slots. Other requests and
        # shared prompt KV precede the dirty range and are never written here.
        length = batch.seq_lens_sum
        origin = len(req.origin_input_ids)
        self.stats["serial_refreshes"] += 1
        for pos in range(start, length):
            slot = batch.req_to_token_pool.req_to_token[req.req_pool_idx, pos:pos+1].long()
            replay = replace(worker, input_ids=worker.input_ids.new_tensor([req.output_ids[pos-origin]]),
                             seq_lens=worker.seq_lens.new_tensor([pos+1]),
                             orig_seq_lens=worker.orig_seq_lens - (length-pos-1),
                             seq_lens_cpu=worker.seq_lens_cpu.new_tensor([pos+1]),
                             seq_lens_sum=pos+1, out_cache_loc=slot)
            result = target.forward_batch_generation(replay)
            self.stats["refreshed_positions"] += 1
            idx = pos-origin+1
            if pos < length-1 and result[1].item() != req.output_ids[idx]:
                removed = length-pos-1
                table = batch.req_to_token_pool.req_to_token[req.req_pool_idx, pos+1:length]
                batch.token_to_kv_pool_allocator.free(table.long())
                table.zero_()
                del req.output_ids[idx:]
                batch.seq_lens.sub_(removed)
                batch.orig_seq_lens.sub_(removed)
                batch.seq_lens_sum -= removed
                batch.out_cache_loc = slot
                scheduler.num_generated_tokens -= removed
                scheduler.decode_token_count -= removed
                req.lag_draft = None
                req.reference_draft = None
                req.repetition_filter = None
                self.stats["rolled_back_tokens"] += removed
                break
        req.verify_dirty_start = None
        return result

    def run_stage(self, scheduler, batch, worker, draft):
        """Propagate cancellation downstream without an extra collective or blocking channel."""
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        self.stats["pp_verification_batches"] += 1
        self.stats["pp_proposed_tokens"] += len(draft)
        proxies = None
        cancelled = False
        if not scheduler.pp_group.is_first_rank:
            received = scheduler.pp_group.recv_tensor_dict(all_gather_group=scheduler.attn_tp_group)
            cancelled = "verification_cancelled" in received
            if not cancelled:
                proxies = PPProxyTensors(received)
        reserved = None if cancelled else self.reserve(batch, worker, draft)
        batch.pp_verify_slots = reserved[0] if reserved is not None else None
        if reserved is None:
            self.stats["pp_stage_cancellations"] += 1
            marker = torch.tensor([-1], dtype=torch.int64, device=batch.device)
            if scheduler.pp_group.is_last_rank:
                return None, marker, False
            return {"verification_cancelled": marker}, None, False
        self.stats["pp_max_virtual_rows"] = max(self.stats["pp_max_virtual_rows"], len(draft) + 1)
        try:
            data, _, graph = scheduler.tp_worker.forward_batch_generation(
                reserved[1], skip_sample=True, received_pp_tensors=proxies)
            if scheduler.pp_group.is_last_rank:
                output = self.select(batch.reqs[0], data, draft)
                return None, torch.tensor(output or [-1], dtype=torch.int64, device=batch.device), graph
            return data, None, graph
        except BaseException:
            reserved[0].release(0)
            raise

    def complete_stage(self, scheduler, batch, payload):
        """Consume the last rank's decision at this microbatch's normal completion point."""
        output = payload.tolist()
        if output == [-1]:
            output = []
        elif (not output or len(output) > len(batch.pp_verify_draft) + 1 or min(output) < 0
              or output[:-1] != list(batch.pp_verify_draft[:len(output)-1])):
            raise RuntimeError("Invalid PP target-verification decision")
        self.finish(scheduler, batch, batch.pp_verify_slots, output)
        batch.pp_verify_slots = None
        batch.pp_verify_draft = None
        return payload[-1:] if output else None


@dataclass
class VerificationSlots:
    batch: object
    slots: torch.Tensor
    old_len: int

    def expand(self, worker, draft):
        batch = self.batch
        req = batch.reqs[0]
        count = len(draft)
        rows = count + 1
        batch.req_to_token_pool.write((req.req_pool_idx, slice(self.old_len, self.old_len + count)),
                                     self.slots.to(torch.int32))
        offsets = torch.arange(rows, device=batch.device, dtype=worker.seq_lens.dtype)
        return replace(worker,
            input_ids=torch.tensor([req.output_ids[-1], *draft], dtype=worker.input_ids.dtype, device=batch.device),
            seq_lens=worker.seq_lens + offsets,
            orig_seq_lens=worker.orig_seq_lens + offsets.to(worker.orig_seq_lens.dtype),
            seq_lens_cpu=worker.seq_lens_cpu + torch.arange(rows, dtype=worker.seq_lens_cpu.dtype),
            seq_lens_sum=rows * self.old_len + count * rows // 2,
            out_cache_loc=torch.cat((worker.out_cache_loc, self.slots)),
            req_pool_indices=worker.req_pool_indices.repeat(rows), lora_ids=[None] * rows)

    def release(self, committed):
        count = self.slots.numel()
        if not 0 <= committed <= count:
            raise RuntimeError("Invalid speculative KV ownership count")
        if committed < count:
            batch = self.batch
            batch.req_to_token_pool.req_to_token[batch.reqs[0].req_pool_idx,
                self.old_len + committed:self.old_len + count] = 0
            batch.token_to_kv_pool_allocator.free(self.slots[committed:])
