"""Repeat the fixed 8 GB experiment with both policies on the same repaired source."""
import collections
import importlib.util
import json
from pathlib import Path
import subprocess


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("fixed_threshold", HERE.parent / "run.py")
experiment = importlib.util.module_from_spec(spec)
spec.loader.exec_module(experiment)
SOURCE = experiment.ROOT / "runtime/kvflow-hmm-confirmed"
COMMIT = "22ab2619dff97589c10282a71de6da623f4a8785"


def lock_design():
    design = json.loads((HERE.parent / "design.json").read_text())
    files = {
        "model_sha256": experiment.MODEL,
        "oracle_sha256": experiment.ORACLE,
        "workload_source_sha256": experiment.ROOT / "scripts/bench_active_hmm.py",
    }
    for key, path in files.items():
        assert experiment.sha(path) == design[key], path
    assert subprocess.check_output(["git", "-C", SOURCE, "rev-parse", "HEAD"], text=True).strip() == COMMIT
    assert not subprocess.check_output(["git", "-C", SOURCE, "status", "--porcelain"])
    design.update(
        original_commit=COMMIT, hmm_commit=COMMIT, baseline_source=str(SOURCE),
        candidate_source=str(SOURCE), baseline_description="Repaired KVFlow, application graph on, HMM off",
        hmm_description="Same repair, no application graph, HMM prefix and host lookahead on",
        order=["kvflow", "hmm", "hmm", "kvflow"], driver_sha256=experiment.sha(Path(__file__)),
        reused_threshold_driver_sha256=experiment.sha(HERE.parent / "run.py"),
        runner_sha256=experiment.sha(experiment.ROOT / "scripts/run_active_hmm.py"),
        rationale="Earlier pristine 8 GB baseline failed mid-run. Both arms now receive the same correctness repairs; compare completed arms only after oracle parity.",
    )
    path = HERE / "design.json"
    if path.exists():
        assert json.loads(path.read_text()) == design
    else:
        experiment.write_json(path, design)


def run_arm(index, arm):
    result = experiment.arm(index, arm)
    path = HERE / f"{index:02}-{arm}"
    if result["completed"]:
        config = json.loads((path / "client/server-config.json").read_text())
        provenance = json.loads((path / "policy-source.json").read_text())
        stats = result["statistics"]
        active = arm == "hmm"
        assert provenance["commit"] == COMMIT and Path(provenance["backend"]) == SOURCE
        assert stats["graph"] == (not active)
        assert bool(config["hmm_cache_model"]) == active
        assert all(config[key] == active for key in ("hmm_cache_prefix_lookahead", "hmm_cache_host_lookahead"))
        assert (result["observed_gpu_slots"], result["observed_host_slots"]) == (12288, 61035)
        rows = experiment.read(path / "client/requests.jsonl")
        result.update(
            matched_histogram=dict(sorted(collections.Counter(row["cached_tokens"] for row in rows).items())),
            matched_fraction_of_prompt=stats["cached_tokens"] / stats["prompt_tokens"],
            matched_fraction_of_fixed_templates=sum(min(row["cached_tokens"], stats["fixed_tokens"])
                for row in rows) / (len(rows) * stats["fixed_tokens"]),
        )
    experiment.write_json(path / "oracle-check.json", result)
    return result


if __name__ == "__main__":
    experiment.HERE = HERE
    experiment.BASE = SOURCE
    experiment.HMM = SOURCE
    lock_design()
    first = [run_arm(1, "kvflow"), run_arm(2, "hmm")]
    reverse = all(run["completed"] and run["oracle_parity"] for run in first)
    result = dict(first_comparison=first, reverse_permitted=reverse)
    experiment.write_json(HERE / "gate.json", result)
    if reverse:
        last = [run_arm(3, "hmm"), run_arm(4, "kvflow")]
        result["reverse_comparison"] = last
        if all(run["completed"] and run["oracle_parity"] for run in last):
            comparison = experiment.compare(sorted(path for path in HERE.glob("[0-9][0-9]-*") if path.is_dir()))
            result["paired_metrics"] = comparison
            experiment.write_json(HERE / "comparison.json", comparison)
    experiment.write_json(HERE / "result.json", result)
