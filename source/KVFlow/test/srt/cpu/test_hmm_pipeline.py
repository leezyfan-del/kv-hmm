import pickle
import unittest
from enum import IntEnum
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner
from sglang.srt.hmm_shadow.pipeline import (
    batch_signature, check_pipeline_args, request_packet, unpack_packet, verify_batch,
)


class Mode(IntEnum):
    EXTEND = 1
    DECODE = 2

    def is_extend(self):
        return self == Mode.EXTEND


class TestPipeline(unittest.TestCase):
    def test_single_request_guard(self):
        cfg = dict(pp_size=3, nnodes=1, max_running_requests=1, page_size=1,
                   disable_overlap_schedule=True, speculative_algorithm=None,
                   enable_mixed_chunk=False, enable_dp_attention=False,
                   hmm_cache_batch_wait_ms=0, hmm_cache_host_lookahead=False,
                   hicache_bulk_load=False, hicache_write_policy="write_through",
                   enable_interrupt=False)
        check_pipeline_args(SimpleNamespace(**cfg))
        for key,value in dict(pp_size=2, max_running_requests=8, hmm_cache_batch_wait_ms=2,
                              hmm_cache_host_lookahead=True, hicache_bulk_load=True).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                check_pipeline_args(SimpleNamespace(**(cfg | {key:value})))

    def test_pipeline_packet_and_local_kv(self):
        req = SimpleNamespace(rid="r", output_ids=[], extend_input_len=8,
                              hmm_retain_tokens=512, hmm_next_agent="2")
        one = SimpleNamespace(reqs=[req], seq_lens_sum=520,
                              forward_mode=Mode.EXTEND, prefix_lens=[512], physical_slots=[1,2])
        packet = pickle.dumps(request_packet(["work"], batch_signature(one)))
        requests, expected = unpack_packet(pickle.loads(packet))
        self.assertEqual(requests, ["work"])
        for slots in [[51,52], [81,82]]:
            one.physical_slots = slots
            verify_batch(1, expected, batch_signature(one))
        one.prefix_lens = [256]
        with self.assertRaisesRegex(RuntimeError,"layout mismatch"):
            verify_batch(1,expected,batch_signature(one))
        one.prefix_lens = [512]
        req.hmm_next_agent = "8"
        with self.assertRaisesRegex(RuntimeError,"layout mismatch"):
            verify_batch(2,expected,batch_signature(one))
        with self.assertRaisesRegex(RuntimeError,"layout mismatch"):
            verify_batch(2,expected,None)
        self.assertEqual(unpack_packet(request_packet([],None)),([],None))
        one.forward_mode=Mode.DECODE
        self.assertIsNone(batch_signature(one)[3])

    def test_compact_decode_preserves_every_field(self):
        prev = (int(Mode.DECODE), "w1", 513, None, 1, 99, 512, None, None)
        cur = (int(Mode.DECODE), "w1", 514, None, 2, 0, 512, None, None)
        for tok in [0, 197, 151643, 2**63-1]:
            updated = cur[:5] + (tok,) + cur[6:]
            packet = request_packet([],updated,prev,is_decode=True)
            self.assertEqual(packet,-1-tok)
            self.assertEqual(unpack_packet(packet),([],packet))
            verify_batch(2,packet,updated,prev)
            for i,v in enumerate([1,"wrong",515,(128,2),3,tok+1,511,"x","y"]):
                altered = updated[:i]+(v,)+updated[i+1:]
                with self.assertRaisesRegex(RuntimeError,"layout mismatch"):
                    verify_batch(1,packet,altered,prev)
                outgoing = request_packet([],altered,prev,is_decode=True)
                if i!=5:
                    self.assertIsInstance(outgoing,tuple)
            self.assertIsInstance(request_packet(["new"],updated,prev,is_decode=True),tuple)
            self.assertIsInstance(request_packet([],updated,None,is_decode=True),tuple)
            self.assertIsInstance(request_packet([],updated,prev,is_decode=False),tuple)
        with self.assertRaisesRegex(RuntimeError,"lacks a previous"):
            verify_batch(1,-1,cur,None)

    def test_compact_transport_has_one_send_and_no_pickle(self):
        from collections import deque
        import torch
        from sglang.srt import utils
        for payload,expected_count in [(-151644,1),(([],("layout",)),2),([],1)]:
            messages = deque()
            with patch.object(torch.cuda,"current_device",return_value="cpu"), \
                 patch.object(torch.Tensor,"cuda",lambda tensor,**kw: tensor), \
                 patch.object(utils.dist,"send",side_effect=lambda t,**kw:messages.append(t.clone())) as send, \
                 patch.object(utils.dist,"recv",side_effect=lambda t,**kw:t.copy_(messages.popleft())) as recv, \
                 patch.object(utils.pickle,"dumps",wraps=utils.pickle.dumps) as dumps:
                utils.point_to_point_pyobj(payload,0,allow_int_header=True)
                restored=utils.point_to_point_pyobj([],1,allow_int_header=True)
                self.assertEqual(restored,payload)
                self.assertEqual(send.call_count,expected_count)
                self.assertEqual(recv.call_count,expected_count)
                self.assertEqual(dumps.call_count,int(expected_count==2))
            self.assertFalse(messages)
        with self.assertRaises(ValueError):
            utils.point_to_point_pyobj(-1,0)

    def test_replicated_workflow_clock(self):
        model = AgentDistanceHMM.fit([["a","b","c","b","a"]] * 8, iterations=2)
        rows = []
        for drift in [0,100,1000]:
            planner = AgentReusePlanner(model, idle_seconds=2)
            output = []
            for t, role in [(1,"a"),(2,"b"),(5,"c")]:
                with patch("time.monotonic",return_value=drift*t):
                    decision = planner.observe("w",role,arrival=t)
                    output.append((decision.clone_posterior.tolist(),decision.distances,decision.next_probabilities))
            rows.append(output)
        self.assertEqual(rows[0],rows[1])
        self.assertEqual(rows[1],rows[2])


if __name__=="__main__":
    unittest.main()
