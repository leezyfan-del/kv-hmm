"""KV ownership across HMM-bounded radix admission, retraction and completion."""
import unittest
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.hmm_shadow.cache_policy import HMMCachePolicy
from sglang.srt.managers.schedule_batch import Req, ScheduleBatch
from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams


class Slots:
    """Fail on freeing an unowned slot, including a second free in the same call."""
    device = torch.device("cpu")

    def __init__(self):
        self.next_id = 1
        self.live = set()

    def allocate(self, count):
        ids = torch.arange(self.next_id, self.next_id + count, dtype=torch.int64)
        self.next_id += count
        self.live.update(ids.tolist())
        return ids

    def free(self, ids):
        for slot in ids.tolist():
            self.live.remove(slot)

    def available_size(self):
        return 1024 - len(self.live)


class RequestRows:
    def __init__(self):
        self.req_to_token = torch.full((8, 32), -1000, dtype=torch.int64)
        self.allocated = set()

    def write(self, indices, values):
        self.req_to_token[indices] = values

    def free(self, idx):
        self.allocated.remove(idx)


class TestHMMCacheRetention(unittest.TestCase):
    def setUp(self):
        self.slots = Slots()
        self.rows = RequestRows()
        self.tree = RadixCache(self.rows, self.slots, page_size=1)
        self.prompt = list(range(1, 9))

    def open(self, req, row, length):
        """Model matching, pinning, then allocating new KV as in an ordinary batch."""
        req.init_next_round_input(self.tree)
        self.tree.inc_lock_ref(req.last_node)
        prefix_len = len(req.prefix_indices)
        req.req_pool_idx = row
        self.rows.allocated.add(row)
        self.rows.write((row, slice(prefix_len)), req.prefix_indices)
        self.rows.write((row, slice(prefix_len, length)), self.slots.allocate(length - prefix_len))

    def request(self, cap, row=0):
        req = Req(str(row), None, self.prompt[:], SamplingParams(max_new_tokens=8), agent_id="a")
        req.hmm_retain_tokens = cap
        self.open(req, row, len(self.prompt))
        return req

    def assert_only_tree_remains(self, expected_ids):
        self.assertEqual(set(expected_ids), self.slots.live)
        self.assertFalse(self.rows.allocated)
        self.assertEqual(self.tree.protected_size(), 0)
        self.assertEqual(self.tree.evictable_size(), len(expected_ids))
        self.tree.evict(1000)
        self.assertFalse(self.slots.live)

    def test_unfinished_private_tail_survives_decode_then_is_freed_once(self):
        req = self.request(3)
        allocated = self.rows.req_to_token[0, :8].tolist()
        req.output_ids = [99]
        self.tree.cache_unfinished_req(req)
        self.assertEqual(req.prefix_indices.tolist(), allocated[:3])
        self.assertEqual(self.tree.protected_size(), 3)
        self.assertEqual(self.slots.live, set(allocated))
        self.assertEqual(self.rows.req_to_token[0, 3:8].tolist(), allocated[3:])
        self.tree.evict(1000)  # The published prefix is locked.
        self.assertEqual(self.slots.live, set(allocated))
        self.rows.write((0, slice(8, 9)), self.slots.allocate(1))
        req.output_ids.append(100)
        self.tree.cache_finished_req(req)
        self.assert_only_tree_remains(allocated[:3])

    def test_immediately_finished_request_with_a_longer_shared_prefix(self):
        shared = self.slots.allocate(6)
        self.tree.insert(self.prompt[:6], shared)
        req = self.request(3)
        self.assertEqual(req.prefix_indices.tolist(), shared.tolist())
        req.output_ids = [42]
        self.tree.cache_finished_req(req)
        self.assert_only_tree_remains(shared.tolist())

    def test_same_batch_peer_inserts_longer_prefix_during_prefill(self):
        req = self.request(3)
        private = self.rows.req_to_token[0, :8].tolist()
        # A peer that initially missed the same prefix publishes its KV first.
        shared = self.slots.allocate(8)
        self.tree.insert(self.prompt, shared)
        req.output_ids = [99]
        self.tree.cache_unfinished_req(req)
        self.assertEqual(req.prefix_indices.tolist(), shared[:3].tolist())
        self.assertEqual(self.rows.req_to_token[0, :3].tolist(), shared[:3].tolist())
        self.assertTrue(self.slots.live.isdisjoint(private[:3]))
        self.assertTrue(set(private[3:]).issubset(self.slots.live))
        self.tree.cache_finished_req(req)
        self.assert_only_tree_remains(shared.tolist())

    def test_recomputed_host_only_prefix_is_owned_by_hiradix(self):
        # Exercise HiRadix's insertion and host-node splitting without CUDA DMA.
        tree = HiRadixCache.__new__(HiRadixCache)
        tree.cache_controller = Mock(write_policy="write_back")
        tree.token_to_kv_pool_host = Mock()
        tree.enable_storage = False
        RadixCache.__init__(tree, self.rows, self.slots, page_size=1)
        self.tree = tree
        original = self.slots.allocate(6)
        tree.insert(self.prompt[:6], original)
        host_only = tree.root_node.children[self.prompt[0]]
        host_only.host_value = torch.arange(101, 107, dtype=torch.int64)
        self.slots.free(host_only.value)
        tree.evictable_size_ -= 6
        host_only.value = None

        req = self.request(3)
        self.assertEqual((len(req.prefix_indices), req.host_hit_length), (0, 6))
        recomputed = self.rows.req_to_token[0, :3].tolist()
        req.output_ids = [99]
        tree.cache_unfinished_req(req)
        self.assertEqual(req.prefix_indices.tolist(), recomputed)
        tree.cache_finished_req(req)
        self.assertEqual(self.slots.live, set(recomputed))
        self.assertEqual((tree.protected_size(), tree.evictable_size()), (0, 3))
        matched = tree.match_prefix(self.prompt)
        self.assertEqual(matched.device_indices.tolist(), recomputed)
        self.assertEqual(matched.host_hit_length, 3)
        self.assertFalse(self.rows.allocated)

    def test_chunked_then_retracted_then_rescheduled(self):
        req = self.request(2)
        initial = self.rows.req_to_token[0, :8].tolist()
        req.fill_ids = self.prompt[:4]
        self.tree.cache_unfinished_req(req, chunked=True)
        self.assertEqual(req.prefix_indices.tolist(), initial[:4])
        req.fill_ids = self.prompt
        req.output_ids = [80]
        self.tree.cache_unfinished_req(req)
        self.assertEqual(req.prefix_indices.tolist(), initial[:4])
        # Execute the production retraction method; a longer peer remains scheduled.
        peer = SimpleNamespace(origin_input_ids=[30], output_ids=[31, 32],
                               sampling_params=SamplingParams(max_new_tokens=8))
        batch = SimpleNamespace(reqs=[req, peer], seq_lens=torch.tensor([8, 2]),
                                tree_cache=self.tree, req_to_token_pool=self.rows,
                                token_to_kv_pool_allocator=self.slots, is_hybrid=False,
                                _evict_tree_cache_if_needed=Mock())

        def keep(keep_indices):
            batch.reqs = [batch.reqs[i] for i in keep_indices]

        batch.filter_batch = keep
        args = SimpleNamespace(disaggregation_mode="null", page_size=1, speculative_algorithm=None)
        retracted, _ = ScheduleBatch.retract_decode(batch, args)
        self.assertEqual(retracted, [req])
        self.assertEqual(self.slots.live, set(initial[:4]))
        self.assertFalse(self.rows.allocated)
        self.assertEqual(self.tree.protected_size(), 0)
        self.open(req, row=1, length=9)  # Recompute prompt and prior output.
        req.output_ids.append(81)
        self.tree.cache_finished_req(req)
        self.assert_only_tree_remains(initial[:4])

    def test_unstable_natural_language_boundaries_keep_the_tail(self):
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.templates, policy.previous_prompt, policy.boundary_support = {}, {}, {}
        core = list(range(32))
        req = SimpleNamespace(agent_id="a")
        for suffix in ([40, 1], [50, 2], [50, 3], [51, 8]):
            req.origin_input_ids = core + suffix
            policy.remember_template(req, standalone=False)
        self.assertEqual(policy.boundary_support["a"], 1)
        for suffix in ([52], [53]):
            req.origin_input_ids = core + suffix
            policy.remember_template(req, standalone=False)
        self.assertEqual(policy.boundary_support["a"], policy.boundary_confirmations)
        req.origin_input_ids = core + [50, 1]
        policy.remember_template(req, standalone=True)
        policy.remember_template(req, standalone=True)
        self.assertEqual(policy.boundary_support["a"], policy.boundary_confirmations)
        self.assertEqual(policy.templates["a"], req.origin_input_ids)

    def test_template_lookup_stops_at_last_proven_edge(self):
        self.tree.insert([1, 2, 3, 4], torch.arange(4))
        self.tree.insert([1, 2, 5], torch.arange(3) + 10)
        boundary = self.tree.root_node.children[1]
        self.assertIs(HMMCachePolicy.template_node(self.tree, [1, 2, 3]), boundary)
        self.assertIs(HMMCachePolicy.template_node(self.tree, [1, 2, 9]), boundary)
        self.assertIs(HMMCachePolicy.template_node(self.tree, [1, 2, 5]), boundary.children[5])
        self.assertIs(HMMCachePolicy.template_node(self.tree, [9]), self.tree.root_node)

    def test_predicted_prefetch_is_consumed_once(self):
        # Repeated prefill processing, e.g. after retraction, may enter the hook
        # again. There is only one submission for this request.
        node = SimpleNamespace(parent=self.tree.root_node, key=[1], last_access_time=1.,
                               id=4, evicted=True, backuped=True, loading=False)
        self.tree.root_node.children[1] = node
        self.tree.load_back = Mock(return_value=torch.tensor([100]))
        self.tree.load_cache_event = Mock()
        scheduler = SimpleNamespace(tree_cache=self.tree,
                                    agent_manager=SimpleNamespace(agent_to_last_nodes={"b": [node]}),
                                    server_args=SimpleNamespace(disable_prefetch=False, disable_kv_pf=False))
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.stats = Counter()
        policy.prefix_lookahead = False
        req = SimpleNamespace(hmm_next_agent="b", output_ids=[1],
                              sampling_params=SamplingParams(max_new_tokens=5))
        policy.after_prefill(scheduler, req)
        policy.after_prefill(scheduler, req)
        self.tree.load_back.assert_called_once()
        self.assertEqual(policy.stats["prefetches"], 1)


if __name__ == "__main__":
    unittest.main()
