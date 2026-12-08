"""Check both fused MHA paths with fragmented GPU slots and pinned host data."""
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.mem_cache.memory_pool_host import MHATokenToKVPoolHost


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires CUDA")
class TestHiCacheBulkLoad(unittest.TestCase):
    def test_scatter_load(self):
        layers, capacity, width = 3, 240, 192
        host = torch.empty((2, layers, capacity, width), dtype=torch.int16, pin_memory=True)
        host.copy_(torch.arange(host.numel()).reshape_as(host))
        device = torch.empty_like(host, device="cuda")
        def pointers(table):
            return torch.tensor([layer.data_ptr() for layer in table],
                                device="cuda", dtype=torch.uint64)
        src = MHATokenToKVPoolHost.__new__(MHATokenToKVPoolHost)
        src.k_data_ptrs, src.v_data_ptrs = pointers(host[0]), pointers(host[1])
        src.layer_num = layers
        src.token_stride_size = width * host.element_size()
        dst = SimpleNamespace(k_data_ptrs=pointers(device[0]), v_data_ptrs=pointers(device[1]))
        rng = torch.Generator().manual_seed(7)
        for count in (1, 7, 8, 9, 128):
            with self.subTest(count=count):
                origin = torch.randperm(capacity, generator=rng)[:count]
                target = torch.randperm(capacity, generator=rng)[:count]
                expected = torch.full_like(host, -10)
                expected[:, :, target] = host[:, :, origin]
                with torch.cuda.stream(torch.cuda.Stream()):
                    device.fill_(-10)
                    src.load_to_device_all_layer(dst, origin.cuda(), target.cuda())
                    actual = device.cpu()
                self.assertTrue(torch.equal(actual, expected))


if __name__ == "__main__":
    unittest.main()
