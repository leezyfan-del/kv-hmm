"""Confirm a fixed boundary-stability rule with the same setting on both workloads."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
import run_active_hmm as driver
from bench_active_hmm import write_json

spec = importlib.util.spec_from_file_location("peer_bench", HERE.parent / "peer/run.py")
peer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(peer)


def study(label, device, roles, source):
    peer.TEST = range(20, 26)
    natural = label == "peer-021-026"
    opts = SimpleNamespace(device=device, profile="branch", instances=6 if natural else 8,
                           cohort="test" if natural else "confirmation", instance_offset=0,
                           tokens=1536 if natural else 3072, host_gib=2,
                           model=roles, markov_model=None, candidate_flag=["--hmm-cache-prefix-lookahead"],
                           baseline_source=ROOT/"runtime/kvflow-ab-baseline", candidate_source=source,
                           audit=False, audit_waits=False, log_level="info")
    runs = []
    for i, arm in enumerate(("kvflow", "hmm", "hmm", "kvflow"), 1):
        run = HERE/label/f"{i:02d}-{arm}"
        if not run.exists():
            with patch.object(driver, "replay", peer.replay if natural else driver.replay):
                driver.serve_one(opts, arm, run)
        runs.append(run)
    report = driver.compare(runs)
    if natural:
        fields = ("prompt", "input_ids", "output_ids", "finish_reason")
        reference = None
        for run in runs:
            rows = [json.loads(s) for s in (run/"client/requests.jsonl").read_text().splitlines()]
            data = [[row[k] for k in fields] for row in rows]
            if reference is not None and reference != data:
                raise ValueError("Natural-language downstream inputs or outputs differ")
            reference = data
    write_json(HERE/label/"comparison.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", required=True)
    parser.add_argument("--label", choices=["peer-021-026", "confirmation"], required=True)
    args = parser.parse_args()
    source = ROOT/"runtime/kvflow-hmm-confirmed"
    model = (HERE.parent/"peer/peer-agent.json" if args.label == "peer-021-026"
             else HERE.parent/"active-agent.json")
    study(args.label, args.device, model, source)
