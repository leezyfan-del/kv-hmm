"""Compare greedy outputs for two completed runs of the same checkpoint and trace."""
import argparse
import json
from pathlib import Path
import re


def load_run(path):
    summary = json.loads((path / "result.json").read_text())
    if summary["status"] != "passed":
        raise ValueError(f"Incomplete run: {path}")
    rows = [json.loads(line) for line in (path / "requests.jsonl").read_text().splitlines()]
    if len(rows) != summary["measured_requests"]:
        raise ValueError(f"Request count differs from summary: {path}")
    config = json.loads((path / "server-config.json").read_text())
    example = json.loads((path / "finqa-example.json").read_text())
    return summary, config, rows, example


def attention_backends(path, config):
    with (path / "server.log").open() as log:
        for line in log:
            hybrid = re.search(r"Using hybrid attention backend.*decode_backend=(\w+), prefill_backend=(\w+)", line)
            if hybrid:
                return {"prefill": hybrid[2], "decode": hybrid[1]}
    return {kind: config.get(f"{kind}_attention_backend") or config["attention_backend"]
            for kind in ("prefill", "decode")}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    ref, ref_cfg, reference, ref_example = load_run(args.reference)
    run, cfg, candidate, example = load_run(args.candidate)
    for key in ("model", "revision", "trace", "trace_sha256", "rounds"):
        if ref[key] != run[key]:
            raise ValueError(f"Different {key}")
    for key in ("dtype", "pp_size", "tp_size", "chunked_prefill_size", "random_seed", "sampling_backend"):
        if ref_cfg[key] != cfg[key]:
            raise ValueError(f"Different {key}")
    kernels = attention_backends(args.reference, ref_cfg)
    if kernels != attention_backends(args.candidate, cfg):
        raise ValueError("Different effective attention backends; inspect server.log")
    if ref_example["input"] != example["input"]:
        raise ValueError("PEER questions differ")
    example_equal = all(ref_example[k]["output_ids"] == example[k]["output_ids"] for k in ("first", "replay"))
    differences = []
    matching_tokens = total_tokens = matched_prefix_lengths = 0
    for a, b in zip(reference, candidate, strict=True):
        if any(a[k] != b[k] for k in ("agent", "round", "stage")):
            raise ValueError("Different request ordering")
        pairs = list(zip(a["output_ids"], b["output_ids"], strict=True))
        unequal = [i for i, (x, y) in enumerate(pairs) if x != y]
        prefix_a = a["meta_info"]["cached_tokens"]
        prefix_b = b["meta_info"]["cached_tokens"]
        matched_prefix_lengths += int(prefix_a == prefix_b)
        total_tokens += len(pairs)
        matching_tokens += len(pairs) - len(unequal)
        if unequal:
            differences.append(dict(round=a["round"], stage=a["stage"], agent=a["agent"],
                                    first_differing_token=unequal[0], cached_tokens=[prefix_a, prefix_b]))
    report = dict(model=ref["model"], revision=ref["revision"], trace_sha256=ref["trace_sha256"],
                  attention_backends=kernels,
                  reference=args.reference.name, candidate=args.candidate.name,
                  gpu_cache_capacities=[ref_cfg["max_total_tokens"], cfg["max_total_tokens"]],
                  peer_outputs_equal=example_equal, measured_requests=len(reference),
                  matching_sequences=len(reference) - len(differences),
                  matched_prefix_lengths=matched_prefix_lengths,
                  matching_tokens=matching_tokens, total_tokens=total_tokens, differences=differences)
    output = json.dumps(report, indent=2) + "\n"
    if args.output:
        args.output.write_text(output)
    print(output, end="")
    return int(bool(differences) or not example_equal)


if __name__ == "__main__":
    raise SystemExit(main())
