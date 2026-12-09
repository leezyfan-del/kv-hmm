"""Tests for online HSMM duration adaptation, heap GPU eviction, selective write-through, and JIT prefetch."""
import sys
import unittest
from collections import Counter, OrderedDict, defaultdict, deque
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "python/sglang/srt"))
from hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner
from hmm_shadow.cache_policy import HMMCachePolicy
from hmm_shadow.workflow_starts import WorkflowStartForecaster
from managers.agent_manager import AgentManager
from managers.cache_controller import CacheOperation
from mem_cache.hiradix_cache import HiRadixCache
from mem_cache.radix_cache import RadixCache, TreeNode
from sampling.sampling_params import SamplingParams


class _DummyAllocator:
    device = torch.device("cpu")

    def __init__(self, cap=1000):
        self.cap = cap
        self.used = set()
        self.next_id = 1

    def alloc(self, n):
        if len(self.used) + n > self.cap:
            return None
        ids = torch.arange(self.next_id, self.next_id + n, dtype=torch.int64)
        self.next_id += n
        self.used.update(ids.tolist())
        return ids

    def free(self, ids):
        for i in ids.tolist():
            self.used.remove(i)

    def available_size(self):
        return self.cap - len(self.used)


class _DummyCC:
    def __init__(self, alloc, write_policy="write_through"):
        self.write_policy = write_policy
        self.mem_pool_device_allocator = alloc
        self.ack_write_queue = Mock()
        self.ack_write_queue.empty.return_value = True
        self.ack_load_queue = Mock()
        self.ack_load_queue.empty.return_value = True
        self.next_host = 1000
        self.backed = set()
        self.writes = []

    def write(self, device_indices, priority=None, node_id=0):
        self.writes.append((node_id, len(device_indices)))
        h = torch.arange(self.next_host, self.next_host + len(device_indices), dtype=torch.int64)
        self.next_host += len(device_indices)
        self.backed.update(h.tolist())
        return h

    def evict_device(self, device_indices, host_indices):
        self.mem_pool_device_allocator.free(device_indices)
        return len(device_indices)

    def evict_host(self, host_indices):
        for i in host_indices.tolist():
            self.backed.discard(i)
        return len(host_indices)

    def reset(self):
        pass


class TestOnlineHSMMAndOpt(unittest.TestCase):
    def test_hsmm_sojourn_hazard_and_incremental_demand(self):
        # Train HMM on short loops, then observe online consistent 3-step sojourn before exit.
        model = AgentDistanceHMM.fit([["a", "a", "b", "c"]] * 8, clones=2, iterations=10)
        planner = AgentReusePlanner(model, confidence=0.6, max_instances=4, idle_seconds=60)
        t = 0.0
        for w in range(8):
            wid = f"wf-{w}"
            for step in ("a", "a", "a", "b", "c"):
                t += 1.0
                planner.observe(wid, step, arrival=t)
        # Check a fresh workflow at sojourn d=1 vs d=3:
        d1 = planner.observe("test-w", "a", arrival=t + 1.0)
        d2 = planner.observe("test-w", "a", arrival=t + 2.0)
        d3 = planner.observe("test-w", "a", arrival=t + 3.0)
        self.assertGreater(d1.next_probabilities["a"], d3.next_probabilities["a"])
        self.assertGreater(d3.next_probabilities["b"], d1.next_probabilities["b"])

        # Verify incremental _agent_demand matches direct sum across active instances and cleans up on forget.
        expected = defaultdict(float)
        for inst in planner._instances.values():
            for k, v in inst.sparse_scores.items():
                expected[k] += v
        for k, v in expected.items():
            self.assertAlmostEqual(planner.agent_demand(k), v, places=9)
        for wid in list(planner._instances):
            planner.forget(wid)
        self.assertEqual(planner.all_demands(), {})

    def test_oov_online_adaptation(self):
        model = AgentDistanceHMM.fit([["a", "b"]] * 4, clones=1, iterations=5)
        planner = AgentReusePlanner(model, confidence=0.6)
        # First transitions from unseen role stay abstained.
        first = planner.observe("w0", "unseen_x", arrival=1.0)
        self.assertTrue(first.abstained)
        planner.observe("w0", "unseen_y", arrival=2.0)
        # After sufficient online transitions, OOV role adapts and forecasts.
        for i in range(1, 5):
            planner.observe(f"w{i}", "unseen_x", arrival=10.0 + i * 2)
            planner.observe(f"w{i}", "unseen_y", arrival=11.0 + i * 2)
        adapted = planner.observe("w_eval", "unseen_x", arrival=30.0)
        self.assertFalse(adapted.abstained)
        self.assertGreater(adapted.next_probabilities["unseen_y"], 0.8)

    def test_priority_heap_gpu_eviction_and_selective_write_through(self):
        alloc = _DummyAllocator(1000)
        cc = _DummyCC(alloc)
        am = AgentManager(hold_step=2, prefetch_step=2)
        tree = HiRadixCache.__new__(HiRadixCache)
        tree.cache_controller = cc
        tree.token_to_kv_pool_host = Mock()
        tree.enable_storage = False
        tree.enable_holding = True
        tree.write_through_threshold = 1
        tree.load_back_threshold = 0
        tree.tp_world_size = 1
        tree._write_through_locked = set()
        tree.ongoing_write_through = {}
        tree.ongoing_load_back = {}
        tree.ongoing_prefetch = {}
        tree.ongoing_backup = {}
        RadixCache.__init__(tree, None, alloc, page_size=1, agent_manager=am)

        model = AgentDistanceHMM.fit([["entry", "hot", "cold"]] * 6, clones=1, iterations=5)
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.planner = AgentReusePlanner(model, confidence=0.6)
        policy.queued_agents = {}
        policy.pending_graph = None
        policy.distances = {}
        policy.templates = {}
        policy.boundary_support = {}
        tree.device_retention_score = policy.device_retention_score
        tree.should_write_backup = policy.should_write_backup
        tree.should_backup_on_evict = policy.should_backup_on_evict

        # First insert on a leaf (hit_count=1) must defer D2H write-back.
        tree.insert(list(range(100, 180)), alloc.alloc(80))
        cold_leaf = tree.root_node.children[100]
        cold_leaf.agents["cold"] = "cold"
        self.assertEqual(len(cc.writes), 0)

        # Second hit on hot prefix (hit_count=2) triggers write-back.
        tree.insert(list(range(200, 280)), alloc.alloc(80))
        hot_leaf = tree.root_node.children[200]
        hot_leaf.agents["hot"] = "hot"
        hot_leaf.hit_count = 1
        tree._inc_hit_count(hot_leaf)
        self.assertEqual(len(cc.writes), 1)
        tree.dec_lock_ref(hot_leaf)
        tree._write_through_locked.clear()
        tree.ongoing_write_through.clear()

        # Make "hot" high demand via planner (predicted next at d=1 after "entry").
        policy.planner.observe("w1", "cold", arrival=1.0)
        policy.planner.observe("w2", "entry", arrival=2.0)
        hot_leaf.last_access_time = 1.0  # Older LRU than cold_leaf
        cold_leaf.last_access_time = 5.0
        tree.insert(list(range(300, 320)), alloc.alloc(20))
        tail_leaf = tree.root_node.children[300]
        tail_leaf.agents["cold"] = "cold"
        tail_leaf.last_access_time = 100.0  # Most recent LRU, but unbacked hit_count=1 tail

        # Evicting 90 tokens must evict tail_leaf (20) and cold_leaf (80), sparing hot_leaf!
        tree.evict(90)
        self.assertTrue(tail_leaf.evicted)
        self.assertTrue(cold_leaf.evicted)
        self.assertFalse(hot_leaf.evicted)
        # Disposable cold_leaf (score < 0.35) should not have triggered D2H on evict.
        self.assertEqual(len(cc.writes), 1)

    def test_multi_template_alternating_boundaries(self):
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.templates, policy.previous_prompt, policy.boundary_support = {}, {}, {}
        policy._role_prompts = defaultdict(lambda: deque(maxlen=4))
        tmpl_a = list(range(100, 140))
        tmpl_b = list(range(200, 240))
        req = SimpleNamespace(agent_id="exec")
        for i in range(4):
            req.origin_input_ids = tmpl_a + [900 + i]
            policy.remember_template(req, standalone=False)
            req.origin_input_ids = tmpl_b + [950 + i]
            policy.remember_template(req, standalone=False)
        self.assertEqual(policy.boundary_support["exec"], policy.boundary_confirmations)

    def test_jit_prefetch_and_cache_operation_events(self):
        op1 = CacheOperation(torch.tensor([1]), torch.tensor([2]), node_id=1, priority=1)
        op1.ready_events.append("ev1")
        op2 = CacheOperation(torch.tensor([3]), torch.tensor([4]), node_id=2, priority=1)
        op2.ready_events.append("ev2")
        op1.merge(op2)
        self.assertEqual(op1.ready_events, ["ev1", "ev2"])

        node = SimpleNamespace(
            parent=None, key=[1] * 64, last_access_time=1.0, id=7, evicted=True, backuped=True, loading=False
        )
        tree = RadixCache(None, _DummyAllocator(1000), page_size=1)
        node.parent = tree.root_node
        tree.root_node.children[1] = node
        tree.load_back = Mock(return_value=torch.arange(64))
        tree.load_cache_event = Mock()
        dummy_running = [
            SimpleNamespace(sampling_params=SamplingParams(max_new_tokens=100), output_ids=[1])
            for _ in range(3)
        ]
        scheduler = SimpleNamespace(
            tree_cache=tree,
            running_batch=SimpleNamespace(reqs=dummy_running),
            cur_batch=None,
            agent_manager=SimpleNamespace(agent_to_last_nodes={"next": [node]}),
            server_args=SimpleNamespace(disable_prefetch=False, disable_kv_pf=False),
        )
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.stats = Counter()
        policy.prefix_lookahead = False
        policy.templates = {}
        policy.queued_agents = {}
        policy.pending_graph = None

        req = SimpleNamespace(
            hmm_next_agent="next",
            output_ids=[1],
            sampling_params=SamplingParams(max_new_tokens=100),
        )
        policy.after_prefill(scheduler, req)
        # Deferred because inflight=3 > 2 and remaining=99 > 48.
        tree.load_back.assert_not_called()
        self.assertIsNotNone(req.hmm_jit_prefetch)
        # Still far from end -> stays deferred.
        req.output_ids = [1] * 50
        policy.fire_jit_prefetch(scheduler, req)
        tree.load_back.assert_not_called()
        # Within trigger window (rem=20 <= 24) -> fires!
        req.output_ids = [1] * 80
        policy.fire_jit_prefetch(scheduler, req)
        tree.load_back.assert_called_once()

    def test_bottom_up_cold_evictable_tokens_on_chunked_chain(self):
        alloc = _DummyAllocator(10000)
        cc = _DummyCC(alloc)
        am = AgentManager(hold_step=2, prefetch_step=2)
        tree = HiRadixCache.__new__(HiRadixCache)
        tree.cache_controller = cc
        tree.token_to_kv_pool_host = Mock()
        tree.enable_storage = False
        tree.enable_holding = True
        tree.write_through_threshold = 1
        tree.load_back_threshold = 0
        tree.tp_world_size = 1
        tree._write_through_locked = set()
        tree.ongoing_write_through = {}
        tree.ongoing_load_back = {}
        tree.ongoing_prefetch = {}
        tree.ongoing_backup = {}
        RadixCache.__init__(tree, None, alloc, page_size=1, agent_manager=am)

        model = AgentDistanceHMM.fit([["s0", "s1", "s2", "s3"]] * 6, clones=1, iterations=5)
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.planner = AgentReusePlanner(model, confidence=0.6)
        policy.queued_agents = {}
        policy.pending_graph = None
        policy.distances = {}
        policy.templates = {}
        policy.boundary_support = {}
        # Chunked prefill split: 1024 -> 1024 -> 1024 -> 1023 -> 1 = 4096 tokens.
        prompt = list(range(4096))
        kv = alloc.alloc(4096)
        for end in (1024, 2048, 3072, 4095):
            tree.insert(prompt[:end], kv[:end], chunked=True)
        tree.insert(prompt, kv, chunked=False)
        for nid in list(tree.ongoing_write_through):
            n = tree.ongoing_write_through.pop(nid)
            if nid in tree._write_through_locked:
                tree._write_through_locked.discard(nid)
                tree.dec_lock_ref(n)
        tip = tree.match_prefix(prompt).last_device_node
        # Walk up to label every segment on the chain with finished stage s0.
        cur = tip
        while cur is not tree.root_node:
            cur.agents["s0"] = "s0"
            cur.host_value = torch.arange(len(cur.key), dtype=torch.int64)
            cur = cur.parent
        policy.planner.observe("wf1", "s3", arrival=1.0)
        # Outermost leaf is only 1 token, yet bottom-up aggregation recovers all 4096 cold tokens!
        cold = policy._cold_evictable_tokens(tree, 0.5)
        self.assertEqual(cold, 4096)

    def test_terminal_state_does_not_pollute_demand(self):
        roles = [[str(i) for i in range(10)]] * 20
        model = AgentDistanceHMM.fit(roles, clones=2, iterations=15)
        planner = AgentReusePlanner(model, confidence=0.6, max_instances=64, idle_seconds=600)
        t = 0.0
        for r in range(10):
            wid = f"wf-{r}"
            for step in roles[0]:
                t += 1.0
                planner.observe(wid, step, arrival=t)
        self.assertAlmostEqual(planner.agent_demand("9"), 0.0, places=6)

    def test_inferred_workflow_start_forecaster_and_interleave(self):
        # 1-target sequential chain (no metadata end probs)
        roles_b1 = [[str(i) for i in range(10)]] * 20
        m1 = AgentDistanceHMM.fit(roles_b1, clones=2, iterations=10)
        f1 = WorkflowStartForecaster(m1, idle_seconds=60.0)
        self.assertEqual(f1.targets, ("0",))
        self.assertEqual(f1.min_handoffs, 1)
        def clone_slice(model, full_p, role):
            idx = model._ids[role] * model.clones
            return full_p[idx : idx + model.clones]

        p = None
        for step in roles_b1[0][:-1]:
            p = m1.update(p, step)
            f1.observe("wf0", step, clone_slice(m1, p, step), 1.0)
        p = m1.update(p, "9")
        p_9 = clone_slice(m1, p, "9")
        self.assertEqual(f1.observe("wf0", "9", p_9, 2.0), ())  # only 1st wf end (handoffs=0)
        p0 = m1.update(None, "0")
        self.assertEqual(f1.observe("wf1", "0", clone_slice(m1, p0, "0"), 3.0), ())
        self.assertEqual(f1.observe("wf1", "9", p_9, 4.0), ("0",))  # 1 handoff -> forecasts start!

        # 2-target start workflow (50/50 split between 'a0' and 'a1' -> end at 'end0'/'end1')
        roles_b2 = []
        for k in range(20):
            s = k % 2
            roles_b2.append([f"a{s}", "mid", f"end{s}"])
        m2 = AgentDistanceHMM.fit(roles_b2, clones=2, iterations=10)
        f2 = WorkflowStartForecaster(m2, idle_seconds=60.0)
        self.assertEqual(set(f2.targets), {"a0", "a1"})
        f2.observe("w0", "a0", clone_slice(m2, m2.update(None, "a0"), "a0"), 1.0)
        f2.observe("w0", "end0", clone_slice(m2, m2.update(None, "end0"), "end0"), 2.0)
        f2.observe("w1", "a1", clone_slice(m2, m2.update(None, "a1"), "a1"), 3.0)
        self.assertEqual(set(f2.observe("w1", "end1", clone_slice(m2, m2.update(None, "end1"), "end1"), 4.0)), {"a0", "a1"})
        # Interleaving concurrent workflow breaks serial handoff streak.
        f2.observe("w2", "a0", clone_slice(m2, m2.update(None, "a0"), "a0"), 5.0)
        f2.observe("w3", "a1", clone_slice(m2, m2.update(None, "a1"), "a1"), 6.0)
        self.assertEqual(f2.observe("w3", "end1", clone_slice(m2, m2.update(None, "end1"), "end1"), 7.0), ())

    def test_pressure_gated_retention_and_write_backup(self):
        alloc = _DummyAllocator(32768)
        cc = _DummyCC(alloc)
        am = AgentManager(hold_step=2, prefetch_step=1)
        tree = HiRadixCache.__new__(HiRadixCache)
        tree.cache_controller = cc
        tree.token_to_kv_pool_host = Mock()
        tree.enable_storage = False
        tree.enable_holding = True
        tree.write_through_threshold = 1
        tree.load_back_threshold = 0
        tree.tp_world_size = 1
        tree._write_through_locked = set()
        tree.ongoing_write_through = {}
        tree.ongoing_load_back = {}
        tree.ongoing_prefetch = {}
        tree.ongoing_backup = {}
        RadixCache.__init__(tree, None, alloc, page_size=1, agent_manager=am)

        model = AgentDistanceHMM.fit([["planning", "executing"]] * 8, clones=1, iterations=5)
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.planner = AgentReusePlanner(model, confidence=0.6)
        policy.workflow_starts = None
        policy.trim = True
        policy.previous_prompt = {}
        policy.prefix_lookahead = True
        policy.templates = {}
        policy.boundary_support = {}
        policy._role_prompts = defaultdict(lambda: deque(maxlen=4))
        policy._role_template_supports = defaultdict(OrderedDict)
        policy.queued_agents = {}
        policy.distances = {}
        policy.pending_graph = None
        policy.stats = Counter()
        sched = SimpleNamespace(tree_cache=tree, agent_manager=am)

        shared = list(range(300))
        for i in range(5):
            req = SimpleNamespace(
                rid=f"r{i}",
                agent_id="planning",
                origin_input_ids=shared + [5000 + i],
                input_embeds=None,
                multimodal_inputs=None,
                hmm_observation=None,
                hmm_batch_eligible=False,
                hmm_next_agent=None,
                hmm_retain_tokens=None,
                hmm_alternate_agent=None,
                hmm_alternate_prob=0.0,
                hmm_workflow_start_prefetch=False,
            )
            policy.observe(sched, req, f"wf-{i}", arrival=float(i + 1))
        # Plenty of free GPU headroom (32K free, 0 evictions) -> must NOT trim suffixes!
        self.assertEqual(policy.stats["bounded_admissions"], 0)
        # Low unallocated slots alone, when evictable headroom is large (0 evictions), stays unpressured.
        tree.should_write_backup = policy.should_write_backup
        evict_ids = alloc.alloc(26000)
        tree.insert(list(range(10000, 36000)), evict_ids)
        self.assertEqual(tree.evictable_size(), 26000)
        self.assertFalse(policy._under_device_pressure(tree, 0.25))
        # Small shared root-child node (<512) under no pressure skips D2H backup.
        small_node = SimpleNamespace(key=list(range(300)), children={}, hit_count=5, parent=tree.root_node)
        self.assertFalse(policy.should_write_backup(small_node, tree))
        # A 1-token leaf with hit_count=2 whose non-root parent is already backed up MUST back up!
        backed_parent = SimpleNamespace(key=list(range(1023)), backuped=True)
        tip_leaf = SimpleNamespace(key=[4095], children={}, hit_count=2, parent=backed_parent)
        self.assertTrue(policy.should_write_backup(tip_leaf, tree))

        # A single unbacked tail eviction without backed evictions or tight headroom stays unpressured.
        tree._eviction_count = 1
        tree._backed_eviction_count = 0
        self.assertFalse(policy._under_device_pressure(tree, 0.25))

        # Now apply real eviction pressure via _backed_eviction_count > 0 -> trimming and backup engage!
        tree._backed_eviction_count = 1
        req_p = SimpleNamespace(
            rid="rp",
            agent_id="planning",
            origin_input_ids=shared + [9999],
            input_embeds=None,
            multimodal_inputs=None,
            hmm_observation=None,
            hmm_batch_eligible=False,
            hmm_next_agent=None,
            hmm_retain_tokens=None,
            hmm_alternate_agent=None,
            hmm_alternate_prob=0.0,
            hmm_workflow_start_prefetch=False,
        )
        policy.observe(sched, req_p, "wf-p", arrival=10.0)
        self.assertEqual(req_p.hmm_retain_tokens, 300)
        self.assertGreaterEqual(policy.stats["bounded_admissions"], 1)
        self.assertTrue(policy.should_write_backup(small_node, tree))

    def test_locked_parent_one_token_boundary_survives_eviction_and_backs_up(self):
        alloc = _DummyAllocator(768)
        cc = _DummyCC(alloc)
        am = AgentManager(hold_step=2, prefetch_step=1)
        tree = HiRadixCache.__new__(HiRadixCache)
        tree.cache_controller = cc
        tree.token_to_kv_pool_host = Mock()
        tree.enable_storage = False
        tree.enable_holding = True
        tree.write_through_threshold = 1
        tree.load_back_threshold = 0
        tree.tp_world_size = 1
        tree._write_through_locked = set()
        tree.ongoing_write_through = {}
        tree.ongoing_load_back = {}
        tree.ongoing_prefetch = {}
        tree.ongoing_backup = {}
        RadixCache.__init__(tree, None, alloc, page_size=1, agent_manager=am)

        model = AgentDistanceHMM.fit([["s0", "s1"]] * 6, clones=1, iterations=5)
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.planner = AgentReusePlanner(model, confidence=0.6)
        policy.workflow_starts = None
        policy.trim = True
        policy.previous_prompt = {}
        policy.prefix_lookahead = True
        policy.templates = {}
        policy.boundary_support = {}
        policy._role_prompts = defaultdict(lambda: deque(maxlen=4))
        policy._role_template_supports = defaultdict(OrderedDict)
        policy.queued_agents = {}
        policy.distances = {}
        policy.pending_graph = None
        policy.stats = Counter()

        tree.device_retention_score = policy.device_retention_score
        tree.should_write_backup = policy.should_write_backup
        tree.should_backup_on_evict = policy.should_backup_on_evict

        def _flush_writes():
            for nid in list(tree.ongoing_write_through):
                n = tree.ongoing_write_through.pop(nid)
                if nid in tree._write_through_locked:
                    tree._write_through_locked.discard(nid)
                    tree.dec_lock_ref(n)

        # Insert and back up a cold 256-token node [1000..1256].
        cold_keys = list(range(1000, 1256))
        kv_cold = alloc.alloc(256)
        tree.insert(cold_keys, kv_cold)
        matched = tree.insert(cold_keys, kv_cold)
        self.assertEqual(matched, 256)
        _flush_writes()
        cold_node = tree.root_node.children[1000]
        self.assertTrue(cold_node.backuped)
        self.assertEqual(cold_node.lock_ref, 0)

        # Insert shared 256-token root prefix [0..256] and back it up (hit_count=2).
        prefix_keys = list(range(256))
        kv_prefix = alloc.alloc(256)
        tree.insert(prefix_keys, kv_prefix)
        matched = tree.insert(prefix_keys, kv_prefix)
        self.assertEqual(matched, 256)
        _flush_writes()
        self.assertTrue(tree.root_node.children[0].backuped)

        # Insert unbacked branch [256..512] with hit_count=1 (alloc now completely full: 768/768).
        full_keys = list(range(512))
        kv_branch = alloc.alloc(256)
        matched = tree.insert(full_keys, torch.cat([kv_prefix, kv_branch]))
        self.assertEqual(matched, 256)
        self.assertEqual(alloc.available_size(), 0)

        # Simulate req 2 matching [0..511]: splits [256..512] into locked [256..511] + 1-token leaf [511..512].
        res = tree.match_prefix(list(range(511)))
        parent_node = res.last_device_node
        tip_leaf = parent_node.children[511]
        self.assertEqual(tip_leaf.key, [511])
        self.assertFalse(tip_leaf.backuped)
        tree.inc_lock_ref(parent_node)

        # Evicting 1 token under full GPU must spare the 1-token locked-parent child and evict cold_node.
        tree.evict(1)
        self.assertFalse(tip_leaf.evicted)
        self.assertTrue(cold_node.evicted)

        # Releasing lock and finishing req 2 bumps tip_leaf to hit_count=2 and backs it up.
        tree.dec_lock_ref(parent_node)
        dummy_kv = torch.zeros(512, dtype=torch.int64)
        tree.insert(full_keys, dummy_kv)
        _flush_writes()
        self.assertEqual(tip_leaf.hit_count, 2)
        self.assertTrue(tip_leaf.backuped)

        # Proven-reused 1-token boundaries back up on eviction, while unbacked tiny fragments
        # and single-hit tails do not force synchronous D2H copies.
        self.assertTrue(
            policy.should_backup_on_evict(
                SimpleNamespace(key=[511], hit_count=2, parent=SimpleNamespace(backuped=True, hit_count=2)), 0.0
            )
        )
        self.assertTrue(
            policy.should_backup_on_evict(
                SimpleNamespace(key=[511], hit_count=2, parent=SimpleNamespace(backuped=False, hit_count=2)), 0.0
            )
        )
        self.assertFalse(
            policy.should_backup_on_evict(
                SimpleNamespace(key=list(range(16)), hit_count=3, parent=SimpleNamespace(backuped=False, hit_count=3)), 0.0
            )
        )
        self.assertFalse(
            policy.should_backup_on_evict(
                SimpleNamespace(key=[511], hit_count=1, parent=SimpleNamespace(backuped=True, hit_count=2)), 0.0
            )
        )

    def test_root_node_never_pollutes_child_agents(self):
        alloc = _DummyAllocator(1000)
        cc = _DummyCC(alloc)
        am = AgentManager(hold_step=2, prefetch_step=1)
        tree = HiRadixCache.__new__(HiRadixCache)
        tree.cache_controller = cc
        tree.token_to_kv_pool_host = Mock()
        tree.enable_storage = False
        tree.enable_holding = True
        tree.write_through_threshold = 1
        tree.load_back_threshold = 0
        tree.tp_world_size = 1
        tree._write_through_locked = set()
        tree.ongoing_write_through = {}
        tree.ongoing_load_back = {}
        tree.ongoing_prefetch = {}
        tree.ongoing_backup = {}
        RadixCache.__init__(tree, None, alloc, page_size=1, agent_manager=am)

        # Cold request with last_node == root_node must leave root_node.agents empty.
        tree._update_leaf_node_priority(SimpleNamespace(agent_id="a0"), tree.root_node)
        self.assertEqual(tree.root_node.agents, {})

        tree.insert(list(range(1, 11)), alloc.alloc(10))
        tree.insert(list(range(100, 110)), alloc.alloc(10))
        n0 = tree.root_node.children[1]
        n1 = tree.root_node.children[100]
        tree._update_leaf_node_priority(SimpleNamespace(agent_id="a0"), n0)
        tree._update_leaf_node_priority(SimpleNamespace(agent_id="a1"), n1)
        self.assertEqual(set(n0.agents), {"a0"})
        self.assertEqual(set(n1.agents), {"a1"})
        self.assertEqual(tree.root_node.agents, {})

    def test_waiting_queue_backpressure_and_head_cap(self):
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.stats = Counter()
        policy.queued_agents = {}
        policy.pending_graph = None
        policy.prefix_lookahead = False
        policy.templates = {}
        policy.planner = SimpleNamespace(agent_demand=lambda a: 0.0, horizon=5)

        waiting = [SimpleNamespace(agent_id=f"a{i}") for i in range(8)]
        policy.update_waiting_queue_scores(waiting)
        self.assertEqual(set(policy.queued_agents), {"a0", "a1", "a2", "a3"})

        tree = RadixCache(None, _DummyAllocator(10000), page_size=1)
        tree.load_back = Mock(return_value=torch.arange(64))
        tree.load_cache_event = Mock()
        tree.ongoing_load_back = {}
        tree.get_node_chain_status = lambda node: tree.REQ_IS_EVICTED
        tree.REQ_IS_EVICTED = 1
        tree.REQ_IS_READY = 0
        tree._update_agent_to_last_nodes = lambda req, node: None

        # after_prefill skips speculative prefetch when inflight > 2 and waiting_queue >= 4.
        running = [SimpleNamespace(sampling_params=SamplingParams(max_new_tokens=100), output_ids=[1]) for _ in range(3)]
        sched = SimpleNamespace(
            tree_cache=tree,
            running_batch=SimpleNamespace(reqs=running, batch_is_full=True),
            cur_batch=None,
            waiting_queue=waiting,
            agent_manager=SimpleNamespace(agent_to_last_nodes={"a9": []}),
            server_args=SimpleNamespace(disable_prefetch=False, disable_kv_pf=False),
        )
        req = SimpleNamespace(hmm_next_agent="a9", output_ids=[1], sampling_params=SamplingParams(max_new_tokens=100))
        policy.after_prefill(sched, req)
        self.assertFalse(hasattr(req, "hmm_jit_prefetch"))
        tree.load_back.assert_not_called()

        # stage_waiting_queue_prefetch returns early if ongoing_load_back >= 2.
        n0 = SimpleNamespace(key=[1] * 64, evicted=True, backuped=True, loading=False, parent=tree.root_node)
        wreq = SimpleNamespace(agent_id="a0", is_fetched=True, last_host_node=n0, output_ids=[], sampling_params=SamplingParams(max_new_tokens=16))
        tree.ongoing_load_back = {1: object(), 2: object()}
        policy.stage_waiting_queue_prefetch(sched, [wreq], max_stage=2)
        tree.load_back.assert_not_called()

        # Verify min_keep_score=10.0 preserves backed top-4 queued agents (score >= 25.0) from self-eviction.
        tree.ongoing_load_back = {}
        tree.insert(list(range(100, 164)), tree.token_to_kv_pool_allocator.alloc(64))
        resident = tree.root_node.children[100]
        resident.host_value = torch.arange(64, dtype=torch.int64)
        resident.agents["a3"] = "a3"  # queued bonus = 85.0
        tree._collect_leaves_device = lambda: [resident]
        self.assertEqual(policy._cold_evictable_tokens(tree, 10.0), 0)
        self.assertEqual(policy._cold_evictable_tokens(tree, 90.0), 64)

    def test_stage_waiting_queue_counts_ready_and_skips_unprotected(self):
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.stats = Counter()
        policy.queued_agents = {}
        policy.pending_graph = None
        policy.prefix_lookahead = False
        policy.templates = {}
        policy.planner = SimpleNamespace(agent_demand=lambda a: 0.0, horizon=5)

        tree = RadixCache(None, _DummyAllocator(10000), page_size=1)
        tree.load_back = Mock(return_value=torch.arange(64))
        tree.load_cache_event = Mock()
        tree.ongoing_load_back = {}
        tree.REQ_IS_READY = 0
        tree.REQ_IS_LOADING = 1
        tree.REQ_IS_EVICTED = 2
        statuses = {}
        tree.get_node_chain_status = lambda node: statuses[id(node)]
        tree._update_agent_to_last_nodes = lambda req, node: None

        nodes = [
            SimpleNamespace(key=[1] * 64, evicted=True, backuped=True, loading=False, parent=tree.root_node)
            for _ in range(8)
        ]
        waiting = [
            SimpleNamespace(
                agent_id=f"a{i}",
                is_fetched=True,
                last_host_node=nodes[i],
                output_ids=[],
                sampling_params=SamplingParams(max_new_tokens=16),
            )
            for i in range(8)
        ]
        policy.update_waiting_queue_scores(waiting)
        running = [SimpleNamespace(sampling_params=SamplingParams(max_new_tokens=100), output_ids=[1] * 90)]
        sched = SimpleNamespace(
            tree_cache=tree,
            running_batch=SimpleNamespace(reqs=running, batch_is_full=True),
            cur_batch=None,
            waiting_queue=waiting,
            agent_manager=SimpleNamespace(agent_to_last_nodes={}),
            server_args=SimpleNamespace(disable_prefetch=False, disable_kv_pf=False),
        )

        # Case 1: waiting[0] already REQ_IS_READY (or REQ_IS_LOADING) satisfies finishing_soon=1 -> 0 load_back calls.
        for s0 in (tree.REQ_IS_READY, tree.REQ_IS_LOADING):
            tree.load_back.reset_mock()
            statuses.clear()
            for idx, n in enumerate(nodes):
                statuses[id(n)] = s0 if idx == 0 else tree.REQ_IS_EVICTED
            policy.stage_waiting_queue_prefetch(sched, waiting, max_stage=2)
            tree.load_back.assert_not_called()

        # Case 2: waiting[0] is unprotected (not in queued_agents) -> skipped, and waiting[1] (protected) is loaded.
        tree.load_back.reset_mock()
        for n in nodes:
            statuses[id(n)] = tree.REQ_IS_EVICTED
        unprotected_0 = SimpleNamespace(
            agent_id="unprotected",
            is_fetched=True,
            last_host_node=nodes[0],
            output_ids=[],
            sampling_params=SamplingParams(max_new_tokens=16),
        )
        policy.stage_waiting_queue_prefetch(sched, [unprotected_0] + waiting[1:], max_stage=2)
        tree.load_back.assert_called_once()
        self.assertIs(tree.load_back.call_args[0][0], nodes[1])

        # Case 3: waiting[0] protected & evicted with finishing_soon=1 -> load_back called once on nodes[0].
        tree.load_back.reset_mock()
        policy.stage_waiting_queue_prefetch(sched, waiting, max_stage=2)
        tree.load_back.assert_called_once()
        self.assertIs(tree.load_back.call_args[0][0], nodes[0])


if __name__ == "__main__":
    unittest.main()
