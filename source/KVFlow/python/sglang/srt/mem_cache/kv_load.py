"""Indexed pinned-host KV loads for short MHA prefixes."""

import triton
import triton.language as tl


@triton.jit(do_not_specialize=["count"])
def _load_short_prefix(
    host_k_table, host_v_table, device_k_table, device_v_table,
    host_slots, device_slots, count, WORDS: tl.constexpr, TILE: tl.constexpr,
):
    # Give each layer its own CTA. A warp looping through all layers exposes
    # too few parallel host reads when only a handful of tokens are requested.
    layer = tl.program_id(1)
    rows = tl.program_id(0) * 4 + tl.arange(0, 4)
    words = tl.arange(0, TILE)
    source = tl.load(host_slots + rows, mask=rows < count, other=0)
    target = tl.load(device_slots + rows, mask=rows < count, other=0)
    host_k = tl.load(host_k_table + layer).to(tl.pointer_type(tl.uint32))
    host_v = tl.load(host_v_table + layer).to(tl.pointer_type(tl.uint32))
    device_k = tl.load(device_k_table + layer).to(tl.pointer_type(tl.uint32))
    device_v = tl.load(device_v_table + layer).to(tl.pointer_type(tl.uint32))
    mask = (rows[:, None] < count) & (words[None, :] < WORDS)
    src = source[:, None] * WORDS + words[None, :]
    dst = target[:, None] * WORDS + words[None, :]
    tl.store(device_k + dst, tl.load(host_k + src, mask, other=0), mask)
    tl.store(device_v + dst, tl.load(host_v + src, mask, other=0), mask)


def load_short_prefix(host, device, host_indices, device_indices, *, compile_only=False):
    count = len(host_indices)
    words = host.token_stride_size // 4
    _load_short_prefix.run(
        host.k_data_ptrs, host.v_data_ptrs, device.k_data_ptrs, device.v_data_ptrs,
        host_indices, device_indices, count, words, triton.next_power_of_2(words),
        grid=(triton.cdiv(count, 4), host.layer_num), warmup=compile_only,
    )
