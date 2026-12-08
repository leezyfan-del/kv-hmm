"""Offline evaluator regressions for arrival/completion ordering within a workflow."""

import hashlib
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

_CLI = Path(__file__).resolve().parents[3] / "scripts/hmm_shadow.py"
_SPEC = importlib.util.spec_from_file_location("shadow_trace_cli", _CLI)
cli = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(cli)


def row(owner, sequence, rid, step, arrived, finished, gap, overlap=False):
    return {
        "schema_version": 1, "sequence_id": sequence, "step": step,
        "identity_source": "workflow", "workflow_id": owner, "rid": rid,
        "arrived_at": arrived, "finished_at": finished, "overlap_reset": overlap,
        "gap_seconds": gap, "prefix": rid, "output_tokens": 4, "stop_reason": "length",
    }


def read_rows(rows):
    payload = "".join(json.dumps(item) + "\n" for item in rows).encode()
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "trace.jsonl"
        path.write_bytes(payload)
        segments, owners, checksum = cli.read_trace(path)
    if checksum != hashlib.sha256(payload).hexdigest():
        raise AssertionError("checksum must cover even the excluded observations")
    return segments, owners


class TestShadowTrace(unittest.TestCase):
    def test_overtaking_within_owner(self):
        # The completion stream is A, C, B. Between A and C, B already arrived.
        # Training on A->C would silently change the target from the next arrival.
        rows = [
            row("parallel", "x", "A", 1, 0, 1, None),
            row("sequential", "z", "F", 1, 0, 2, None),
            row("parallel", "x", "C", 2, 3, 4, 2),
            row("parallel", "y", "B", 1, 2, 8, None, overlap=True),
            row("sequential", "z", "G", 2, 9, 10, 7),
        ]
        segments, owners = read_rows(rows)
        self.assertEqual(owners, {("workflow", "parallel"), ("workflow", "sequential")})
        self.assertEqual([[r["rid"] for r in run] for run in segments], [["F", "G"]])

    def test_cross_owner_interleaving_is_preserved(self):
        rows = [
            row("w1", "s1", "A", 1, 0, 2, None),
            row("w2", "s2", "B", 1, 1, 3, None),
            row("w2", "s2", "D", 2, 4, 5, 1),
            row("w1", "s1", "C", 2, 3, 6, 1),
        ]
        segments, owners = read_rows(rows)
        self.assertEqual(owners, {("workflow", "w1"), ("workflow", "w2")})
        self.assertEqual([[r["rid"] for r in run] for run in segments], [["A", "C"], ["B", "D"]])


if __name__ == "__main__":
    unittest.main()
