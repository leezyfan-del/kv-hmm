"""Exercise the shadow hooks on the serving code's Req and RadixCache."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.hmm_shadow.agent_policy import DistanceDecision
from sglang.srt.hmm_shadow.cache_policy import HMMCachePolicy
from sglang.srt.hmm_shadow.hooks import begin_observation
from sglang.srt.managers.io_struct import (
    GenerateReqInput,
    SessionParams,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.schedule_batch import FINISH_ABORT, FINISH_LENGTH, Req
from sglang.srt.managers.session_controller import Session
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.sampling.sampling_params import SamplingParams


class TestShadowHooks(unittest.TestCase):
    def test_batch_instances_and_parallel_samples(self):
        for copies in (1, 2):
            obj = GenerateReqInput(
                input_ids=[[1, 2], [3, 4]],
                workflow_id=["w1", "w2"],
                agent_id=["agent", "agent"],
                sampling_params={"n": copies},
            )
            obj.normalize_batch_and_arguments()
            self.assertEqual([obj[i].workflow_id for i in range(2)], ["w1", "w2"])
            self.assertEqual(obj[1].agent_id, "agent")
        with self.assertRaises(ValueError):
            GenerateReqInput(input_ids=[[1], [2]], workflow_id=["merged"]).normalize_batch_and_arguments()

    def test_first_real_match_survives_rematch(self):
        params = SamplingParams(max_new_tokens=4)
        cache = RadixCache(None, None, page_size=1)
        cache.insert([1, 2], torch.arange(2))
        req = Req("r", None, [1, 2, 3, 4], params, agent_id="shared-role")
        rx = SimpleNamespace(workflow_id="wf", hmm_arrived_at=12.5)
        args = SimpleNamespace(model_path="base", revision="v1")
        req.hmm_observation = begin_observation(rx, req, args)
        with patch.object(cache, "match_prefix", wraps=cache.match_prefix) as matcher:
            req.init_next_round_input(cache)
            node_id = req.last_node.id
            cache.insert([1, 2, 3], torch.arange(3))
            req.init_next_round_input(cache)
            self.assertEqual(matcher.call_count, 2)
        self.assertEqual(len(req.prefix_indices), 3)
        self.assertNotEqual(node_id, req.last_node.id)
        req.output_ids = [11, 11]
        req.finished_reason = FINISH_LENGTH(2)
        recorder = Mock()
        req.hmm_observation.finish(req, recorder)
        event = recorder.submit.call_args.args[0]
        self.assertEqual((event["matched_tokens"], event["node_id"]), (2, node_id))
        self.assertEqual((event["arrived_at"], event["output_tokens"]), (12.5, 2))
        self.assertEqual((event["identity_source"], event["workflow_id"]), ("workflow", "wf"))
        self.assertIsNone(req.hmm_observation)
        self.assertNotIn("token_ids", event)
        rx.workflow_id = None
        self.assertIsNone(begin_observation(rx, req, args))

    def test_native_session_and_abort(self):
        rx = TokenizedGenerateReqInput(
            "req", "", [1, 2, 3], None, SamplingParams(max_new_tokens=2),
            False, -1, 0, None, False, session_params=SessionParams(id="sess"),
            agent_id="shared",
        )
        session = Session(2048, "sess")
        req = session.create_req(rx, None, vocab_size=16, eos_token_ids={0})
        self.assertEqual(req.agent_id, "shared")
        args = SimpleNamespace(model_path="base", revision=None)
        req.hmm_observation = begin_observation(rx, req, args, session)
        self.assertEqual(req.hmm_observation.identity_source, "session")
        same = begin_observation(rx, req, args, session)
        reopened = begin_observation(rx, req, args, Session(2048, "sess"))
        self.assertEqual(req.hmm_observation.session_generation, same.session_generation)
        self.assertNotEqual(same.session_generation, reopened.session_generation)
        req.init_next_round_input(RadixCache(None, None, page_size=1))
        self.assertEqual(req.hmm_observation.match["prefix"], "<miss>")
        self.assertIsNone(req.hmm_observation.match["node_id"])
        req.finished_reason = FINISH_ABORT()
        recorder = Mock()
        req.hmm_observation.finish(req, recorder)
        recorder.submit.assert_not_called()

    def test_active_forecast_identifies_partially_reachable_template(self):
        tree = RadixCache(None, None, page_size=1)
        tree.insert([1, 2], torch.arange(2))
        rx = SimpleNamespace(workflow_id="w", hmm_arrived_at=0.)
        args = SimpleNamespace(model_path="base", revision=None)
        req = Req("r", None, [1, 2, 8], SamplingParams(max_new_tokens=2))
        observer = begin_observation(rx, req, args)
        decision = DistanceDecision({"next": 1}, {"next": 0.9, "cold": 0.1}, False,
                                    np.array([0.25, 0.75]))
        observer.record_active("digest", decision, {"next": [1, 2, 3], "cold": [4]},
                               tree, HMMCachePolicy.template_node)
        prediction = observer.active_prediction
        self.assertEqual(prediction["model_sha256"], "digest")
        self.assertEqual(prediction["clone_posterior"], [0.25, 0.75])
        first, cold = prediction["top_targets"]
        self.assertEqual((first["template_tokens"], first["mapped_tokens"]), (3, 2))
        self.assertEqual(first["template"], observer.prefix_id([1, 2, 3]))
        self.assertIsNotNone(first["node_id"])
        self.assertEqual((cold["node_id"], cold["mapped_tokens"]), (None, 0))


if __name__ == "__main__":
    unittest.main()
