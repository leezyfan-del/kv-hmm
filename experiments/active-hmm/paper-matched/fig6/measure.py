"""Measure the workload-shape quantities of Figure 6 on actual local PEER HTTP traces."""
import hashlib
import json
import statistics
import string
from pathlib import Path

import yaml
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
EXP = HERE.parents[1]
ROOT = EXP.parents[1]
DATA = ROOT / "datasets/peer"
MODEL = ROOT / "models/Meta-Llama-3.1-8B"
questions_file = DATA/"v20240704/FinQA.jsonl"
questions = [json.loads(line)["text"] for line in questions_file.read_text().splitlines() if line]
tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
live_fields = {"planning": {"input"}, "executing": {"background", "input"},
               "expressing": {"background", "input"}, "reviewing": {"input", "expressing_result"}}
templates = {}
for role, variables in live_fields.items():
    parts = yaml.safe_load((DATA/"templates"/f"{role}.yaml").read_text())
    template = "\n\n".join(parts[k].rstrip() for k in ("introduction", "target", "instruction"))
    fixed = []
    for literal, name, _, _ in string.Formatter().parse(template):
        fixed.append(literal)
        if name in variables:
            break
        if name is not None:
            fixed.append({"date":"2024-07-04","chat_history":"","background":""}[name])
    else:
        raise ValueError(f"{role} has no variable input")
    templates[role] = "".join(fixed)

def split_lengths(row):
    assert row["question"] == questions[row["finqa_line"]-1]
    prefix = templates[row["agent"]]
    assert row["prompt"].startswith(prefix)
    encoded = tokenizer(row["prompt"], return_offsets_mapping=True, add_special_tokens=True)
    assert encoded["input_ids"] == row["input_ids"]
    boundary = len(prefix)
    fixed = next((i for i, (_,end) in enumerate(encoded["offset_mapping"]) if end > boundary),
                 len(row["input_ids"]))
    return dict(rid=row["rid"], role=row["agent"], finqa_line=row["finqa_line"],
                             prompt_sha256=row["prompt_sha256"], fixed=fixed,
                             dynamic=len(row["input_ids"])-fixed, output=len(row["output_ids"]))

if __name__ == "__main__":
    profiles = [EXP/"peer", EXP/"peer/keep-tails/fresh-015-020", EXP/"confirmed-boundary/peer-021-026"]
    measurements = []
    for profile in profiles:
        reference = (profile/"01-kvflow/client/requests.jsonl").read_text().splitlines()
        active = (profile/"02-hmm/client/requests.jsonl").read_text().splitlines()
        for left, right in zip(reference, active, strict=True):
            row, other = json.loads(left), json.loads(right)
            fields = ("rid", "prompt", "input_ids", "output_ids", "finish_reason", "question", "agent")
            if not all(row[f] == other[f] for f in fields):
                raise ValueError(f"A/B mismatch for {row['rid']}")
            measurements.append(split_lengths(row))
    assert len({r["rid"] for r in measurements}) == len(measurements) == 72
    out = dict(source_question_sha256=hashlib.sha256(questions_file.read_bytes()).hexdigest(),
               used_question_lines=list(range(9,27)), heldout_questions=18, requests=72,
               definition="Fixed tokens end before the first varying template field; BOS is fixed. "
                          "Any token crossing this character boundary starts the dynamic suffix.",
               scope="Local four-role reconstruction on the PEER Financial QA source, greedy and limited to 64 new tokens. "
                     "The paper's sampled prompts, request traces and exact length distribution are unavailable here.",
               parity="All 72 prompts, input IDs, output IDs and stop reasons equal on each paired run.",
               summary={k:dict(min=min(r[k] for r in measurements),median=statistics.median(r[k] for r in measurements),
                               max=max(r[k] for r in measurements)) for k in ("fixed","dynamic","output")},
               source_profiles=[str(p.relative_to(ROOT)) for p in profiles], rows=measurements)
    (HERE/"lengths.json").write_text(json.dumps(out,ensure_ascii=False,indent=2)+"\n")
