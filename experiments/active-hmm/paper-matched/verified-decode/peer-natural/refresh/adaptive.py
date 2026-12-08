"""Independent natural FinQA comparison using a fixed request-local HMM decoder."""
import argparse
import importlib.util
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("peer_refresh_replay", HERE/"run.py")
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
REVISION = "40cec2cf151e19602d7f21e0d4971ca31e572be1"

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--first", type=int, choices=range(1, 96), default=39)
    parser.add_argument("--width", type=int, choices=range(1, 65), default=31)
    parser.add_argument("--candidate-source", type=Path, default=replay.root/"runtime/kvflow-hmm-lag-draft")
    parser.add_argument("--candidate-revision", default=REVISION)
    opt = parser.parse_args()
    suffix = "" if opt.width == 31 else f"-w{opt.width}"
    folder = HERE / f"adaptive-{opt.first}-{opt.first+5}{suffix}"
    tree = opt.candidate_source.resolve()
    arms = ("kvflow", "hmm-adaptive-refresh", "kvflow-adaptive-refresh")
    for arm in arms:
        replay.serve(arm, opt.first, folder, device=opt.device, gate="adaptive", width=opt.width, candidate=tree, revision=opt.candidate_revision)
    data = {arm: replay.rows(folder/arm/"requests.jsonl") for arm in arms}
    summary = {arm: json.loads((folder/arm/"summary.json").read_text()) for arm in arms}
    for arm, item in summary.items():
        cfg = json.loads((folder/arm/"server-config.json").read_text())
        assert cfg.get("verified_repeat_tokens", 0) == (0 if arm == "kvflow" else opt.width)
        if arm != "kvflow":
            assert cfg["verified_repeat_gate"] == "adaptive" and cfg["verified_repeat_refresh"]
        assert bool(cfg.get("hmm_cache_model")) == arm.startswith("hmm")
        item["client_protocol_label"] = item["arm"]
        item["arm"] = arm
    pairs = {f"{left}/{right}": replay.compare(data[left], data[right])
             for i, left in enumerate(arms) for right in arms[i+1:]}
    for values in pairs.values():
        assert values["total"] == 24
    result = dict(device=opt.device, candidate=opt.candidate_revision, width=opt.width, baseline=replay.baseline, finqa=list(range(opt.first,opt.first+6)),
                  summary=summary, pairs=pairs, original_over_hmm=summary["kvflow"]["elapsed_s"]/summary[arms[1]]["elapsed_s"],
                  graph_adaptive_over_hmm=summary[arms[2]]["elapsed_s"]/summary[arms[1]]["elapsed_s"])
    replay.natural.write_json(folder/"report.json", result)
    print({a:summary[a]["elapsed_s"] for a in arms}, flush=True)
    print({p: (v["identical_prompt_and_ids"],v["identical_output_sequences"],v["matching_positions"]) for p,v in pairs.items()})

if __name__ == "__main__":
    main()
