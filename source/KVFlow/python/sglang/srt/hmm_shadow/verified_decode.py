"""Causal periodic-suffix drafts checked by the target model in one decode batch."""
from collections import Counter
from dataclasses import dataclass, field, replace

import torch

from .lag_draft import LagDraft
from .reference_draft import ReferenceDraft, filter_repetition
from .role_spec import PromptLookupDraft, RoleSpecDraft, RoleSpecModel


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


def _terminal_tokens(req):
    terminal = set()
    params = req.sampling_params
    if not params.ignore_eos:
        terminal.update(params.stop_token_ids or ())
        terminal.update(req.eos_token_ids or ())
        if req.tokenizer is not None:
            terminal.add(req.tokenizer.eos_token_id)
            terminal.update(req.tokenizer.additional_stop_token_ids or ())
    return terminal


def _is_req_eligible(req):
    params = req.sampling_params
    return bool(req.output_ids) and not (
        req.return_hidden_states
        or req.stream
        or req.grammar is not None
        or req.to_abort
        or req.lora_id
        or req.input_embeds is not None
        or req.multimodal_inputs
        or params.min_new_tokens
        or params.stop_strs
        or params.logit_bias
        or params.frequency_penalty
        or params.presence_penalty
        or params.repetition_penalty != 1
    )


class VerifiedDecode:
    def __init__(self, width, gate, refresh=False, max_rows=512, role_spec_model=None):
        self.width = width
        self.gate = gate
        self.refresh = refresh
        self.max_rows = max_rows
        self.role_spec_model = RoleSpecModel.load(role_spec_model) if gate == "rolespec" and role_spec_model else None
        if gate == "rolespec" and self.role_spec_model is None:
            raise ValueError("--verified-repeat-gate rolespec requires --role-spec-model")
        self.stats = Counter()

    def _propose_req(self, req, count):
        if count < 1 or not _is_req_eligible(req):
            return []
        tokens = req.output_ids
        if self.gate == "pld":
            pld = getattr(req, "pld_draft", None)
            if pld is None:
                pld = req.pld_draft = PromptLookupDraft(req.origin_input_ids)
            pld.update(tokens)
            draft = pld.block(count)
            if draft:
                self.stats["pld_proposals"] += 1
            return draft
        if self.gate == "rolespec":
            rs = getattr(req, "role_spec_draft", None)
            if rs is None:
                rs = req.role_spec_draft = RoleSpecDraft(
                    self.role_spec_model, req.origin_input_ids, getattr(req, "agent_id", None)
                )
            rs.update(tokens)
            draft = rs.block(count)
            if draft:
                self.stats["rolespec_proposals"] += 1
            return draft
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
                return []
            draft = history.block(count)
            if draft and self.gate == "adaptive":
                self.stats["reference_proposals"] += 1
            return draft
        if self.gate == "hmm":
            state = getattr(req, "repetition_filter", None)
            if state is None:
                state = req.repetition_filter = RepetitionFilter()
            state.update(tokens)
            if state.repetitive < 0.80:
                return []
        period = suffix_period(tokens, len(tokens))
        return ((period * ((count + len(period) - 1) // len(period)))[:count]
                if period else [])

    def propose(self, batch):
        if not batch.forward_mode.is_decode() or len(batch.reqs) != 1:
            return None
        req = batch.reqs[0]
        if (not batch.sampling_info.is_all_greedy or batch.return_logprob
                or batch.sampling_info.has_custom_logit_processor):
            return None
        count = min(self.width, req.sampling_params.max_new_tokens - len(req.output_ids) - 1,
                    batch.req_to_token_pool.req_to_token.shape[1] - batch.seq_lens_sum)
        return self._propose_req(req, count) or None

    def propose_batch(self, batch):
        bs = len(batch.reqs)
        if (bs < 2
                or not batch.forward_mode.is_decode()
                or not batch.sampling_info.is_all_greedy
                or batch.return_logprob
                or batch.sampling_info.has_custom_logit_processor):
            return None
        row_budget = max(0, self.max_rows - bs)
        if row_budget <= 0:
            return None
        avail_fn = getattr(batch.token_to_kv_pool_allocator, "available_size", None)
        if avail_fn is not None:
            tree = getattr(batch, "tree_cache", None)
            evictable = tree.evictable_size() if tree is not None else 0
            slot_budget = max(0, int(avail_fn()) + evictable - max(256, 2 * bs))
            total_budget = min(row_budget, slot_budget)
        else:
            total_budget = row_budget
        if total_budget <= 0:
            return None
        old_lens = batch.seq_lens.tolist()
        max_ctx = batch.req_to_token_pool.req_to_token.shape[1]
        drafts = []
        for req, old_len in zip(batch.reqs, old_lens):
            count = min(
                self.width,
                req.sampling_params.max_new_tokens - len(req.output_ids) - 1,
                max_ctx - old_len,
            )
            drafts.append(self._propose_req(req, count))
        total_draft = sum(len(d) for d in drafts)
        if not total_draft:
            return None
        if total_draft > total_budget:
            non_empty = [i for i, d in enumerate(drafts) if d]
            target = [0] * bs
            rem = total_budget
            while rem > 0 and non_empty:
                step = max(1, rem // len(non_empty))
                next_active = []
                for i in non_empty:
                    add = min(step, len(drafts[i]) - target[i], rem)
                    target[i] += add
                    rem -= add
                    if target[i] < len(drafts[i]):
                        next_active.append(i)
                    if rem == 0:
                        break
                non_empty = next_active
            drafts = [d[:t] for d, t in zip(drafts, target)]
        return drafts, old_lens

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

    def reserve_batch(self, batch, worker, drafts, old_lens):
        total_draft = sum(len(d) for d in drafts)
        avail_fn = getattr(batch.token_to_kv_pool_allocator, "available_size", None)
        tree = getattr(batch, "tree_cache", None)
        if avail_fn is not None and tree is not None:
            avail = int(avail_fn())
            if avail < total_draft:
                tree.evict(total_draft - avail)
        slots = batch.token_to_kv_pool_allocator.alloc(total_draft)
        if slots is None:
            self.stats["no_free_slots"] += 1
            return None
        tx = BatchedVerificationSlots(batch, slots, drafts, old_lens)
        try:
            return tx, tx.expand(worker)
        except BaseException:
            tx.release_all()
            raise

    def select(self, req, logits, draft):
        top = logits.next_token_logits.topk(2, dim=-1)
        target = top.indices[:, 0].tolist()
        margins = (top.values[:, 0] - top.values[:, 1]).tolist()
        terminal = _terminal_tokens(req)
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

    def _run_batched(self, scheduler, batch, worker):
        proposed = self.propose_batch(batch)
        if proposed is None:
            return None
        drafts, old_lens = proposed
        reserved = self.reserve_batch(batch, worker, drafts, old_lens)
        if reserved is None:
            return None
        tx, verification = reserved
        try:
            logits, _, graph = scheduler.tp_worker.forward_batch_generation(verification, skip_sample=True)
            top = logits.next_token_logits.topk(2, dim=-1)
            targets = top.indices[:, 0].tolist()
            margins = (top.values[:, 0] - top.values[:, 1]).tolist()
            final_tokens = []
            extras = []
            offset = 0
            for req, draft in zip(batch.reqs, drafts):
                c = len(draft)
                span = 1 + c
                end = offset + span
                if c == 0:
                    output = [targets[offset]]
                    extra = 0
                else:
                    output = verified_prefix(draft, targets[offset:end], margins[offset:end], _terminal_tokens(req))
                    if not output:
                        self.stats["serial_rechecks"] += 1
                        output = [targets[offset]]
                        extra = 0
                    else:
                        extra = len(output) - 1
                if extra:
                    req.output_ids.extend(output[:-1])
                final_tokens.append(output[-1])
                extras.append(extra)
                offset = end
            tx.release_per_req(extras)
        except BaseException:
            tx.release_all()
            raise
        self.stats["verified_batches"] += 1
        self.stats["batched_verified_batches"] += 1
        self.stats["proposed_tokens"] += sum(len(d) for d in drafts)
        total_extra = sum(extras)
        if total_extra:
            extras_tensor = torch.tensor(extras, dtype=batch.seq_lens.dtype, device=batch.device)
            batch.seq_lens.add_(extras_tensor)
            batch.orig_seq_lens.add_(extras_tensor.to(batch.orig_seq_lens.dtype))
            batch.seq_lens_sum += total_extra
            scheduler.num_generated_tokens += total_extra
            scheduler.decode_token_count += total_extra
        self.stats["extra_tokens"] += total_extra
        return logits, torch.tensor(final_tokens, dtype=torch.int64, device=batch.device), graph

    def run(self, scheduler, batch, worker):
        if len(batch.reqs) > 1:
            return self._run_batched(scheduler, batch, worker)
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
                req.pld_draft = None
                req.role_spec_draft = None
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
        kwargs = dict(
            input_ids=torch.tensor([req.output_ids[-1], *draft], dtype=worker.input_ids.dtype, device=batch.device),
            seq_lens=worker.seq_lens + offsets,
            orig_seq_lens=worker.orig_seq_lens + offsets.to(worker.orig_seq_lens.dtype),
            seq_lens_cpu=worker.seq_lens_cpu + torch.arange(rows, dtype=worker.seq_lens_cpu.dtype),
            seq_lens_sum=rows * self.old_len + count * rows // 2,
            out_cache_loc=torch.cat((worker.out_cache_loc, self.slots)),
            req_pool_indices=worker.req_pool_indices.repeat(rows),
            lora_ids=[None] * rows,
        )
        if hasattr(worker, "skip_cuda_graph"):
            kwargs["skip_cuda_graph"] = True
        return replace(worker, **kwargs)

    def release(self, committed):
        count = self.slots.numel()
        if not 0 <= committed <= count:
            raise RuntimeError("Invalid speculative KV ownership count")
        if committed < count:
            batch = self.batch
            batch.req_to_token_pool.req_to_token[batch.reqs[0].req_pool_idx,
                self.old_len + committed:self.old_len + count] = 0
            batch.token_to_kv_pool_allocator.free(self.slots[committed:])


@dataclass
class BatchedVerificationSlots:
    batch: object
    slots: torch.Tensor
    drafts: list
    old_lens: list
    slices: list = field(default_factory=list)

    def expand(self, worker):
        batch = self.batch
        reqs = batch.reqs
        bs = len(reqs)
        total_draft = sum(len(d) for d in self.drafts)
        input_ids_list = []
        seq_lens_list = []
        orig_seq_lens_list = []
        seq_lens_cpu_list = []
        out_cache_chunks = []
        req_pool_list = []
        orig_lens_list = worker.orig_seq_lens.tolist()
        cpu_lens_list = worker.seq_lens_cpu.tolist() if worker.seq_lens_cpu is not None else self.old_lens
        pool_indices_list = worker.req_pool_indices.tolist()
        seq_lens_sum = 0
        slot_cursor = 0
        for i, (req, draft, old_len) in enumerate(zip(reqs, self.drafts, self.old_lens)):
            c = len(draft)
            rows = c + 1
            base_tok = req.output_ids[-1] if req.output_ids else int(worker.input_ids[i].item())
            input_ids_list.append(base_tok)
            out_cache_chunks.append(worker.out_cache_loc[i : i + 1])
            start = slot_cursor
            self.slices.append((i, start, c))
            if c:
                input_ids_list.extend(draft)
                req_slots = self.slots[start : start + c]
                batch.req_to_token_pool.write(
                    (req.req_pool_idx, slice(old_len, old_len + c)),
                    req_slots.to(torch.int32),
                )
                slot_cursor += c
                out_cache_chunks.append(req_slots)
            orig_base = orig_lens_list[i]
            cpu_base = cpu_lens_list[i]
            pool_idx = pool_indices_list[i]
            for k in range(rows):
                seq_lens_list.append(old_len + k)
                orig_seq_lens_list.append(orig_base + k)
                seq_lens_cpu_list.append(cpu_base + k)
                req_pool_list.append(pool_idx)
            seq_lens_sum += rows * old_len + c * rows // 2
        total_rows = bs + total_draft
        dev = batch.device
        kwargs = dict(
            input_ids=torch.tensor(input_ids_list, dtype=worker.input_ids.dtype, device=dev),
            seq_lens=torch.tensor(seq_lens_list, dtype=worker.seq_lens.dtype, device=dev),
            orig_seq_lens=torch.tensor(orig_seq_lens_list, dtype=worker.orig_seq_lens.dtype, device=dev),
            seq_lens_cpu=(
                torch.tensor(seq_lens_cpu_list, dtype=worker.seq_lens_cpu.dtype)
                if worker.seq_lens_cpu is not None
                else None
            ),
            seq_lens_sum=seq_lens_sum,
            out_cache_loc=torch.cat(out_cache_chunks),
            req_pool_indices=torch.tensor(req_pool_list, dtype=worker.req_pool_indices.dtype, device=dev),
            lora_ids=[None] * total_rows,
        )
        if hasattr(worker, "skip_cuda_graph"):
            kwargs["skip_cuda_graph"] = True
        return replace(worker, **kwargs)

    def release_per_req(self, committed_counts):
        free_chunks = []
        table = self.batch.req_to_token_pool.req_to_token
        reqs = self.batch.reqs
        for (i, start_slot, c), committed in zip(self.slices, committed_counts, strict=True):
            if not 0 <= committed <= c:
                raise RuntimeError("Invalid speculative KV ownership count")
            if committed < c:
                old_len = self.old_lens[i]
                table[reqs[i].req_pool_idx, old_len + committed : old_len + c] = 0
                free_chunks.append(self.slots[start_slot + committed : start_slot + c])
        if free_chunks:
            self.batch.token_to_kv_pool_allocator.free(torch.cat(free_chunks))

    def release_all(self):
        table = self.batch.req_to_token_pool.req_to_token
        reqs = self.batch.reqs
        for i, _, c in self.slices:
            if c:
                old_len = self.old_lens[i]
                table[reqs[i].req_pool_idx, old_len : old_len + c] = 0
        if self.slots.numel():
            self.batch.token_to_kv_pool_allocator.free(self.slots)
