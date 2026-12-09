import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.managers.agent_manager import AgentManager
from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
from sglang.srt.mem_cache.lora_radix_cache import LoRARadixCache
from sglang.srt.mem_cache.radix_cache import RadixCache, TreeNode


class HiCacheHostEvictionTests(unittest.TestCase):
    def setUp(self):
        self.tree = HiRadixCache.__new__(HiRadixCache)
        self.agent_manager = AgentManager(hold_step=2, prefetch_step=2)
        self.tree.cache_controller = Mock()
        self.tree.token_to_kv_pool_host = Mock()
        self.tree.enable_storage = False
        self.tree.load_back_threshold = 0
        RadixCache.__init__(self.tree, None, None, 1, agent_manager=self.agent_manager)

    def add_host_leaf(self, token, slot, parent=None):
        parent = parent or self.tree.root_node
        node = TreeNode(cache=self.tree)
        node.parent = parent
        node.key = [token]
        node.host_value = torch.tensor([slot])
        parent.children[token] = node
        return node

    def test_host_pressure_evicts_lower_score_before_older_predicted_template(self):
        hot = self.add_host_leaf(1, 5)
        cold = self.add_host_leaf(2, 6)
        hot.last_access_time = 1
        cold.last_access_time = 2
        self.tree.host_retention_scores = lambda tree: {hot.id: 9}
        self.tree.cache_controller.evict_host.return_value = 1
        self.tree.evict_host(1)
        self.assertIsNotNone(hot.host_value)
        self.assertIsNone(cold.host_value)

    def test_eviction_invalidates_every_hint_before_slot_reuse(self):
        leaf = self.add_host_leaf(1, 5)
        sibling = self.add_host_leaf(2, 6)
        sibling.protect_host()
        hints = self.agent_manager.agent_to_last_nodes
        hints['one'] = {leaf, sibling}
        hints['two'] = {leaf}
        # A scheduler prefetch loop can already have captured this old set.
        prior_iter = iter(hints['two'])
        self.tree.cache_controller.evict_host.return_value = 1
        self.tree.evict_host(1)
        self.assertIsNone(leaf.host_value)
        self.assertEqual(hints, {'one': {sibling}, 'two': set()})
        self.assertEqual(list(prior_iter), [leaf])
        self.tree.cache_controller.evict_host.assert_called_once()
        reused = self.add_host_leaf(1, 5)
        self.assertIsNone(self.tree.load_back(leaf))
        self.assertIs(self.tree.root_node.children[1], reused)
        self.tree.cache_controller.load.assert_not_called()
        self.assertEqual(self.tree.evictable_size(), 0)
        self.assertEqual(self.tree.root_node.lock_ref, 1)

    def test_load_rejects_detached_ancestor_before_indices_or_locks(self):
        parent = self.add_host_leaf(1, 4)
        target = self.add_host_leaf(2, 5, parent)
        replacement = self.add_host_leaf(1, 6)
        host = target.host_value
        self.assertIsNone(self.tree.load_back(target, check_reserve=True))
        self.tree.cache_controller.load.assert_not_called()
        self.assertIs(target.host_value, host)
        self.assertIsNone(target.value)
        self.assertEqual(self.tree.root_node.lock_ref, 1)
        self.assertEqual(target.lock_ref, 0)
        self.assertEqual(self.tree.ongoing_load_back, {})
        self.assertEqual(self.tree.evictable_size(), 0)
        self.assertIs(self.tree.root_node.children[1], replacement)

    def test_device_eviction_retry_cannot_reclaim_source_host_leaf(self):
        leaf = self.add_host_leaf(1, 4)
        self.tree.evictable_size_ = 1
        self.tree.token_to_kv_pool_allocator = Mock()
        self.tree.token_to_kv_pool_allocator.available_size.return_value = 0
        self.tree.cache_controller.load.side_effect = [None, torch.tensor([3])]
        self.tree.evict = self.tree.evict_host
        self.assertEqual(self.tree.load_back(leaf, priority=1).tolist(), [3])
        self.tree.cache_controller.evict_host.assert_not_called()
        self.assertIs(self.tree.root_node.children[1], leaf)
        self.assertEqual(leaf.host_ref_counter, 0)
        self.assertTrue(leaf.loading)

    def test_flush_then_same_role_starts_at_new_root(self):
        old_leaf = self.add_host_leaf(1, 4)
        req = SimpleNamespace(agent_id='one')
        self.tree._update_agent_to_last_nodes(req, old_leaf)
        self.agent_manager.agent_last_node_id = old_leaf.id
        for pending in (self.tree.ongoing_load_back, self.tree.ongoing_write_through,
                        self.tree.ongoing_prefetch, self.tree.ongoing_backup):
            pending[old_leaf.id] = old_leaf
        self.tree.enable_storage = True
        self.tree.cache_controller.prefetch_tokens_occupied = 7
        self.tree.reset()
        self.assertEqual(self.tree.cache_controller.prefetch_tokens_occupied, 0)
        self.assertEqual(self.agent_manager.agent_to_last_nodes, {})
        self.assertIsNone(self.agent_manager.agent_last_node_id)
        self.assertFalse(any((self.tree.ongoing_load_back, self.tree.ongoing_write_through,
                              self.tree.ongoing_prefetch, self.tree.ongoing_backup)))
        self.assertIsNone(self.tree.load_back(old_leaf))
        leaf = self.add_host_leaf(1, 4)
        self.tree._update_agent_to_last_nodes(req, leaf)
        self.assertEqual(self.agent_manager.agent_to_last_nodes, {'one': {leaf}})

    def test_plain_and_lora_reset_clear_role_hints(self):
        allocator = SimpleNamespace(device=torch.device('cpu'))
        for cache in (RadixCache, LoRARadixCache):
            with self.subTest(cache=cache.__name__):
                tree = cache(None, allocator, 1, agent_manager=self.agent_manager)
                self.agent_manager.agent_to_last_nodes['one'] = {tree.root_node}
                self.agent_manager.agent_last_node_id = tree.root_node.id
                tree.reset()
                self.assertEqual(self.agent_manager.agent_to_last_nodes, {})
                self.assertIsNone(self.agent_manager.agent_last_node_id)


if __name__ == '__main__':
    unittest.main()
