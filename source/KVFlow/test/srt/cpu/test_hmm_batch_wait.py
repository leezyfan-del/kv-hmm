import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.hmm_shadow.batch_wait import IdlePrefillWindow


class TestIdlePrefillWindow(unittest.TestCase):
    def setUp(self):
        self.window = IdlePrefillWindow(20)
        self.clock = patch("sglang.srt.hmm_shadow.batch_wait.time.perf_counter").start()
        self.clock.return_value = 10.001
        self.sleep = patch("sglang.srt.hmm_shadow.batch_wait.time.sleep").start()
        self.addCleanup(patch.stopall)
        self.tree = SimpleNamespace(
            REQ_IS_READY=2, REQ_IS_LOADING=1, REQ_IS_EVICTED=0,
            get_node_chain_status=lambda node: node.state,
            load_back=Mock(side_effect=lambda node, **kw: setattr(node, "state", 1)),
        )
        self.sched = SimpleNamespace(
            waiting_queue=[], get_num_allocatable_reqs=lambda n: 4,
            running_batch=SimpleNamespace(reqs=[]), chunked_req=None, tree_cache=self.tree,
        )

    def add(self, state, start=10.):
        req = SimpleNamespace(queue_time_start=start, hmm_batch_eligible=True,
                              last_host_node=SimpleNamespace(state=state),
                              output_ids=[], finished=lambda: False,
                              init_next_round_input=Mock())
        self.sched.waiting_queue.append(req)
        return req

    def test_single_starts_demand_load_and_grace_expires(self):
        self.add(0)
        self.assertTrue(self.window.defer(self.sched))
        self.tree.load_back.assert_called_once()
        self.clock.return_value = 10.004
        self.assertFalse(self.window.defer(self.sched))

    def test_pair_can_proceed_together_before_deadline(self):
        self.add(2)
        second = self.add(0)
        self.assertTrue(self.window.defer(self.sched))
        second.last_host_node.state = 2
        self.assertFalse(self.window.defer(self.sched))

    def test_budget_anchored_to_oldest_even_with_new_arrivals(self):
        self.add(2)
        self.add(1, start=10.005)
        self.clock.return_value = 10.019
        self.assertTrue(self.window.defer(self.sched))
        self.add(0, start=10.020)
        self.clock.return_value = 10.021
        self.assertFalse(self.window.defer(self.sched))
        self.tree.load_back.assert_not_called()

    def test_chunk_decode_untagged_and_failed_reservation(self):
        first = self.add(0)
        self.sched.chunked_req = object()
        self.assertFalse(self.window.defer(self.sched))
        self.sched.chunked_req = None
        self.sched.running_batch.reqs = [object()]
        self.assertFalse(self.window.defer(self.sched))
        self.sched.running_batch.reqs = []
        first.hmm_batch_eligible = False
        self.assertFalse(self.window.defer(self.sched))
        first.hmm_batch_eligible = True
        self.tree.load_back.side_effect = None
        self.assertFalse(self.window.defer(self.sched))
        self.sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main()
