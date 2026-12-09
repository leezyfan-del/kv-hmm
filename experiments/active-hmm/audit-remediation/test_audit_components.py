"""CPU unit tests for audit remediation components across both worktrees and metrics."""
from collections import Counter, OrderedDict, defaultdict, deque
import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
AUDITED_PY = ROOT / "runtime/kvflow-hsmm-audited/python"
BASELINE_PY = ROOT / "runtime/kvflow-repaired-baseline/python"

sys.path.insert(0, str(HERE))
import metrics


class TestAuditMetrics(unittest.TestCase):
    def test_periodicity_distinguishes_legacy_collapse_from_english(self):
        legacy_file = ROOT / "experiments/active-hmm/paper-matched/verified-decode/long-b1/kvflow/requests.jsonl"
        legacy_outputs = []
        if legacy_file.exists():
            for line in legacy_file.read_text().splitlines():
                row = json.loads(line)
                if len(row.get("output_ids", [])) >= 16:
                    legacy_outputs.append(row["output_ids"])
        if legacy_outputs:
            legacy_stats = metrics.evaluate_non_degeneracy(legacy_outputs)
            self.assertGreater(legacy_stats["periodic_collapse_rate"], 0.90)

        # Synthetic non-repeating English-like diverse token IDs must score 0.0 collapse.
        diverse = [[1000 + ((i * 37 + j * 131) % 9000) + j for j in range(64)] for i in range(20)]
        ok_stats = metrics.evaluate_non_degeneracy(diverse)
        self.assertEqual(ok_stats["periodic_collapse_rate"], 0.0)
        self.assertGreater(ok_stats["mean_unique_token_ratio"], 0.80)
        self.assertGreater(ok_stats["corpus_distinct_4"], 0.80)

    def test_parity_and_ci95(self):
        a = [{"rid": "r1", "prompt_sha256": "abc", "output_ids": [1, 2, 3], "finish_reason": {"type": "length"}}]
        b = [{"rid": "r1", "prompt_sha256": "abc", "output_ids": [1, 2, 3], "finish_reason": {"type": "length"}}]
        res = metrics.verify_token_parity(a, b)
        self.assertEqual(res["exact_requests"], 1)
        self.assertEqual(res["identical_token_positions"], 3)
        ci = metrics.mean_sd_ci95([10.0, 12.0, 11.0, 13.0])
        self.assertAlmostEqual(ci["mean"], 11.5)
        self.assertGreater(ci["ci95"], 0.0)


class TestAuditedHSMMAndRoleSpec(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(AUDITED_PY))

    def test_multibranch_belady_non_abstention_and_single_branch_prefetch(self):
        from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner
        from sglang.srt.hmm_shadow.cache_policy import HMMCachePolicy

        # 4-branch latent-domain workflow with persistence p=0.92 across even stages
        seqs = []
        domains = ["Val", "Cred", "Acct", "Mac"]
        for d in range(4):
            for _ in range(10):
                seqs.append([f"s0_{domains[d]}", "s1_Shared", f"s2_{domains[d]}", "s3_Shared"])
        # Add minor cross-domain transitions
        seqs.append(["s0_Val", "s1_Shared", "s2_Cred", "s3_Shared"])
        model = AgentDistanceHMM.fit(seqs, clones=4, iterations=15)
        model.metadata = {"distance_cdf_threshold": 0.22, "prefetch_threshold": 0.35, "alt_prefetch_threshold": 0.30}
        planner = AgentReusePlanner(model, confidence=0.6)

        # Observe stage 0 specialist -> stage 1 shared: posterior identifies Val domain (~0.9)
        d0 = planner.observe("w1", "s0_Val", arrival=1.0)
        self.assertIn("s1_Shared", d0.distances)
        self.assertGreater(planner.agent_demand("s1_Shared"), 0.5)

        d1 = planner.observe("w1", "s1_Shared", arrival=2.0)
        self.assertFalse(d1.abstained)
        self.assertGreater(d1.next_probabilities["s2_Val"], 0.75)
        self.assertIn("s2_Val", d1.distances)
        self.assertGreater(planner.agent_demand("s2_Val"), planner.agent_demand("s2_Cred"))

        # Even starting cold at s1_Shared (uniform 4-way split), distances & sparse_scores MUST be populated!
        d_cold = planner.observe("w_cold", "s1_Shared", arrival=3.0)
        self.assertTrue(len(d_cold.distances) >= 4)
        self.assertTrue(any(k.startswith("s2_") for k in d_cold.reuse_scores))

        # High-posterior (>0.75) prefetch must NOT set hmm_alternate_agent
        policy = HMMCachePolicy.__new__(HMMCachePolicy)
        policy.planner = AgentReusePlanner(model, confidence=0.6)
        policy.workflow_starts = None
        policy.trim = False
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
        sched = SimpleNamespace(
            tree_cache=None,
            agent_manager=SimpleNamespace(update_agent_timestep=lambda d, g: None),
        )
        r0 = SimpleNamespace(
            agent_id="s0_Val", origin_input_ids=list(range(100)), input_embeds=None,
            multimodal_inputs=None, hmm_observation=None, hmm_batch_eligible=False,
            hmm_next_agent=None, hmm_alternate_agent=None, hmm_alternate_prob=0.0,
        )
        policy.observe(sched, r0, "wf-high", arrival=1.0)
        r1 = SimpleNamespace(
            agent_id="s1_Shared", origin_input_ids=list(range(100)), input_embeds=None,
            multimodal_inputs=None, hmm_observation=None, hmm_batch_eligible=False,
            hmm_next_agent=None, hmm_alternate_agent=None, hmm_alternate_prob=0.0,
        )
        policy.observe(sched, r1, "wf-high", arrival=2.0)
        self.assertEqual(r1.hmm_next_agent, "s2_Val")
        self.assertIsNone(r1.hmm_alternate_agent)

    def test_pld_and_rolespec_em_and_causality(self):
        from sglang.srt.hmm_shadow.role_spec import PromptLookupDraft, RoleSpecDraft, RoleSpecModel

        # PromptLookupDraft matches k=4,3,2 causally without peeking ahead
        prompt = [10, 20, 30, 40, 50, 60, 70]
        pld = PromptLookupDraft(prompt)
        pld.update([10, 20, 30, 40])
        self.assertEqual(pld.block(3), [50, 60, 70])

        # Train RoleSpecModel exclusively on synthetic Train outputs
        train_recs = [
            {
                "agent_id": "s0_Val",
                "origin_input_ids": [1, 2, 3, 4, 100, 101, 102, 103, 104, 105],
                "output_ids": [100, 101, 102, 103, 104, 105, 200, 201, 202, 203],
            }
            for _ in range(6)
        ]
        model = RoleSpecModel.fit(train_recs, vocab_size=500, em_iterations=8)
        model.gate_threshold = 0.4
        model.min_ngram_prob = 0.5
        model.selected_width = 4
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "rolespec.json"
            model.save(path, metadata={"test_files_read": False, "train_sha256": "deadbeef"})
            loaded = RoleSpecModel.load(path)
            self.assertFalse(loaded.metadata["test_files_read"])
            # Reject if test_files_read is not False
            bad = json.loads(path.read_text())
            bad["metadata"]["test_files_read"] = True
            bad_path = Path(tmp) / "bad.json"
            bad_path.write_text(json.dumps(bad))
            with self.assertRaises(ValueError):
                RoleSpecModel.load(bad_path)

            draft = RoleSpecDraft(loaded, [1, 2, 3, 4, 100, 101, 102, 103, 104, 105], "s0_Val")
            draft.update([100, 101, 102])
            prop = draft.block(4)
            self.assertEqual(prop[:3], [103, 104, 105])


class TestRepairedBaselineFixes(unittest.TestCase):
    def test_detached_host_leaf_cleanup_and_print_helper(self):
        # Load modules in isolation via subprocess to avoid mixing sys.modules with audited tree
        import subprocess
        code = f"""
import sys
sys.path.insert(0, {str(BASELINE_PY)!r})
from types import SimpleNamespace
from unittest.mock import Mock
import torch
from sglang.srt.managers.agent_manager import AgentManager
from sglang.srt.mem_cache.hiradix_cache import HiRadixCache
from sglang.srt.mem_cache.radix_cache import RadixCache

class Alloc:
    device = torch.device("cpu")
    def __init__(self): self.next_id = 1; self.live = set()
    def alloc(self, n):
        ids = torch.arange(self.next_id, self.next_id + n, dtype=torch.int64)
        self.next_id += n; self.live.update(ids.tolist()); return ids
    def free(self, ids):
        for i in ids.tolist(): self.live.discard(i)
    def available_size(self): return 100 - len(self.live)

alloc = Alloc()
cc = Mock(write_policy="write_through")
cc.evict_host = Mock(side_effect=lambda h: len(h))
am = AgentManager(hold_step=2, prefetch_step=1)
tree = HiRadixCache.__new__(HiRadixCache)
tree.cache_controller = cc
tree.token_to_kv_pool_host = Mock()
tree.enable_storage = False
tree.enable_holding = True
tree.write_through_threshold = 2
tree.tp_world_size = 1
tree.load_back_threshold = 0
tree.ongoing_load_back = {{}}
tree.ongoing_write_through = {{}}
tree._write_through_locked = set()
RadixCache.__init__(tree, None, alloc, page_size=1, agent_manager=am)

kv = alloc.alloc(16)
tree.insert(list(range(16)), kv)
leaf = tree.root_node.children[0]
leaf.agents["a0"] = "a0"
am.agent_to_last_nodes["a0"].add(leaf)

# Simulate evicted host node
alloc.free(leaf.value)
tree.evictable_size_ -= 16
leaf.value = None
leaf.host_value = torch.arange(16)
leaf.last_access_time = 1.0

# _print_helper must work with str agents without AttributeError
tree._print_helper(tree.root_node, 0)

# evict_host must clear leaf from agent_to_last_nodes and clear host_value
tree.evict_host(16)
assert leaf.host_value is None
assert leaf not in am.agent_to_last_nodes["a0"]

# load_back on detached leaf must safely return None
assert tree.load_back(leaf) is None
print("BASELINE_OK")
"""
        out = subprocess.check_output([sys.executable, "-c", code], text=True)
        self.assertIn("BASELINE_OK", out)


if __name__ == "__main__":
    unittest.main()
