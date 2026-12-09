"""Regressions for state isolation and asynchronous trace boundaries."""
import json
import queue
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

SRT = Path(__file__).resolve().parents[3] / "python/sglang/srt"
sys.path.insert(0, str(SRT))
from hmm_shadow.runtime import ShadowRecorder


def event(owner, start, prefix, session=None):
    return dict(identity_source="session" if session else "workflow",
                workflow_id=owner, session_generation=session, rid=f"{owner}-{start}",
                arrived_at=start, finished_at=start + 1., prefix=prefix,
                output_tokens=2, stop_reason="length")


class TestShadowRecorder(unittest.TestCase):
    def record(self, feed, **kwargs):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "trace.jsonl"
            recorder = ShadowRecorder(path, **kwargs)
            try:
                feed(recorder)
            finally:
                recorder.close()
            return [json.loads(line) for line in path.read_text().splitlines()]

    def test_overlap_reopen_and_history_eviction(self):
        def feed(recorder):
            for row in [event("a", 2, "p", "open1"), event("b", 1, "q"),
                        event("a", 5, "q", "open1"), event("a", 5.5, "p", "open1"),
                        event("a", 8, "p", "open2"), event("b", 9, "p")]:
                recorder.submit(row)

        rows = self.record(feed, capacity=2)
        self.assertEqual([r["step"] for r in rows], [1, 1, 2, 1, 1, 1])
        self.assertEqual(rows[2]["sequence_id"], rows[0]["sequence_id"])
        self.assertEqual(rows[2]["gap_seconds"], 2)
        self.assertTrue(rows[3]["overlap_reset"])
        self.assertNotEqual(rows[4]["sequence_id"], rows[3]["sequence_id"])
        self.assertEqual(len({r["server_run_id"] for r in rows}), 1)

    def test_missing_event_breaks_the_sequence(self):
        def feed(recorder):
            recorder.submit(event("x", 0, "p"))
            with patch.object(recorder._queue, "put_nowait", side_effect=queue.Full):
                recorder.submit(event("x", 2, "q"))
            recorder.submit(event("x", 4, "r"))

        rows = self.record(feed)
        self.assertEqual([r["step"] for r in rows], [1, 1])
        self.assertNotEqual(rows[0]["sequence_id"], rows[1]["sequence_id"])
        self.assertEqual(rows[1]["dropped_total"], 1)
