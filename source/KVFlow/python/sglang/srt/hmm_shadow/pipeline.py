"""CPU metadata carried on the existing adjacent-stage PP request channel."""


def check_pipeline_args(args):
    supported = (
        args.pp_size == 3 and args.nnodes == 1 and args.max_running_requests == 1
        and args.page_size == 1 and args.disable_overlap_schedule
        and not args.speculative_algorithm and not args.enable_mixed_chunk
        and not args.enable_dp_attention and not args.hmm_cache_batch_wait_ms
        and not args.hmm_cache_host_lookahead and not args.hicache_bulk_load
        and args.hicache_write_policy == "write_through"
        and not args.enable_interrupt
    )
    if not supported:
        raise ValueError(
            "Experimental PP HMM requires three local stages, max-running-requests=1, "
            "page-size=1, non-overlap scheduling and write-through, without mixed chunks, "
            "DP attention, speculation, interrupts, bulk or host lookahead, or batch wait."
        )


def batch_signature(batch):
    if batch is None:
        return None
    if len(batch.reqs) != 1:
        raise RuntimeError("PP HMM only supports one request per microbatch")
    req = batch.reqs[0]
    # PP assigns different physical KV slot indices on each GPU. Compare the
    # logical interval that each rank intends to prefill and the decode position.
    interval = (batch.prefix_lens[0], req.extend_input_len) if batch.forward_mode.is_extend() else None
    return (int(batch.forward_mode), req.rid, batch.seq_lens_sum, interval,
            len(req.output_ids), req.output_ids[-1] if req.output_ids else None,
            req.hmm_retain_tokens, req.hmm_next_agent, getattr(req, "hmm_alternate_agent", None))


def next_decode_layout(previous, token_id):
    if previous is None or previous[3] is not None:
        raise RuntimeError("PP compressed decode lacks a previous decode layout")
    mode, rid, seq_len, _, output_len, _, retain, next_role, alternate = previous
    return (mode, rid, seq_len + 1, None, output_len + 1, token_id, retain, next_role, alternate)


def verify_batch(rank, expected, actual, previous=None):
    if isinstance(expected, int):
        if expected >= 0:
            raise RuntimeError("PP compact layout header must be negative")
        expected = next_decode_layout(previous, -1 - expected)
    if expected != actual:
        raise RuntimeError(f"PP HMM layout mismatch at stage {rank}: upstream={expected}, local={actual}")


def request_packet(requests, signature, previous=None, *, is_decode=False):
    if (not requests and is_decode and previous is not None and previous[3] is None
            and len(signature) == len(previous) == 9):
        token = signature[5]
        # Only use this representation when expanding it produces the *entire*
        # original signature. A change to any other field takes the full path.
        if isinstance(token, int) and 0 <= token < 2**63 and next_decode_layout(previous, token) == signature:
            return -1 - token
    return (requests, signature) if requests or signature is not None else []


def unpack_packet(packet):
    if isinstance(packet, int):
        return [], packet
    return packet if packet else ([], None)
