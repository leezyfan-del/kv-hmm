"""Verify each logged request against its own row in the source gzip."""
import gzip
import hashlib
import json
from pathlib import Path
from statistics import mean


HERE = Path(__file__).resolve().parent
design = json.loads((HERE/"design.json").read_text())
dataset = Path(design["input_file"])
assert hashlib.sha256(dataset.read_bytes()).hexdigest() == design["source_sha256"]
with gzip.open(dataset, "rt") as handle:
    flows = [json.loads(line) for line in handle]

audit = {}
for d in sorted(p for p in HERE.glob("[0-9][0-9]-*") if p.is_dir()):
    probe = d.name.startswith("04-")
    files = sorted(d.glob("*-requests.jsonl"))
    pooled = {}
    orig_roles, workflow_ids = set(), set()
    for file in files:
        with file.open() as inp:
            for line in inp:
                row = json.loads(line)
                wid, rnd, stage = (row[field] for field in ("workflow", "round_id", "stage"))
                key = (wid, rnd, stage)
                assert key not in pooled
                flow = flows[wid]
                original = flow["runs"][rnd][stage]
                ids = flow["agents"][original["agent"]]+original["suffix"]
                sha = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
                assert (row["agent"],row["prompt_sha256"],row["input_tokens"]) == (original["agent"],sha,len(ids))
                assert len(row["output_ids"]) == 256
                assert row["finish_reason"].get("type") == "length"
                pooled[key] = row
                orig_roles.add(row["agent"])
                workflow_ids.add(row["owner"])
    expected = {(wid, rnd, stage) for wid in range(64 if probe else 4)
                for rnd in ([0] if probe else [0,1,2]) for stage in range(1 if probe else 10)}
    assert set(pooled) == expected
    measured = [r for key,r in pooled.items() if probe or key[1] > 0]
    graph_files = list(d.glob("probe-*-summary.json" if probe else "heldout-*-summary.json"))
    rounds = [json.loads(p.read_text()) for p in graph_files]
    final = json.loads((d/"server-final.json").read_text())
    settings = json.loads((d/"server-config.json").read_text())
    evidence = dict(exact_original_request_ids=set(pooled)==expected,checked_requests_including_calibration=len(pooled),
        measured_requests=len(measured),original_roles=len(orig_roles),workflow_instances=len(workflow_ids),
        correct_length_stops=len(measured),output_tokens=sum(len(r["output_ids"]) for r in measured),
        prompt_tokens=sum(r["input_tokens"] for r in measured),cached_tokens=sum(r["cached_tokens"] for r in measured),
        graph_requests=sum(r["graph_calls"] for r in rounds),graph_http_seconds=sum(r["graph_seconds"] for r in rounds),
        measured_mean_request_http_s=mean(r["e2e_s"] for r in measured),
        actual_source_commit=json.loads((d/"launch.json").read_text())["source_commit"],
        actual_gpu_kv=settings["max_total_tokens"],actual_cap=settings["max_running_requests"],
        hierarchical=settings["enable_hierarchical_cache"])
    if isinstance(final.get("internal_states"),list):
        evidence["active_hmm_counters"]=[s["hmm_cache_stats"] for s in final["internal_states"] if "hmm_cache_stats" in s]
    audit[d.name] = evidence
(HERE/"source-replay-audit.json").write_text(json.dumps(audit,indent=2)+"\n")
