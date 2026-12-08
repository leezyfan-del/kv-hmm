"""Measure Figure 6 on the executed PEER reconstruction with 512 generated role prompts."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics

from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
ROOT = PAPER.parents[2]
RUNS = PAPER / "fig7-reconstructed/runs"
DATA = ROOT / "datasets/peer"
MODEL = ROOT / "models/Meta-Llama-3.1-8B"
ROLES = ("planning", "executing", "expressing", "reviewing")


def read_lines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def common_prefix(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def summary(values):
    return dict(min=min(values), median=statistics.median(values), mean=statistics.mean(values),
                max=max(values), total=sum(values))


def prefix_sharing(sequences):
    # In lexical order the longest common prefix with any other sequence is
    # attained by a neighbor. The left neighbor also gives the trie insertion cost.
    ordered = sorted(sequences)
    adjacent = [0] + [common_prefix(x, y) for x, y in zip(ordered, ordered[1:])] + [0]
    lengths = [len(s) for s in ordered]
    shared = sum(adjacent)
    return dict(templates=len(ordered), distinct_fixed_sequences=len(set(ordered)),
                total_fixed_tokens=sum(lengths), unique_fixed_prefix_positions=sum(lengths)-shared,
                fraction_removed_by_prefix_deduplication=shared/sum(lengths) if sum(lengths) else 0,
                longest_match_to_another_template=summary([max(a, b) for a,b in zip(adjacent, adjacent[1:])]))


def main():
    generated_path = DATA / "reconstructed/generated.jsonl"
    frozen_path = RUNS / "captured-inputs.jsonl"
    question_path = DATA / "v20240704/FinQA.jsonl"
    question_lines = question_path.read_bytes().splitlines(keepends=True)
    templates = {r["template_id"]:r for r in read_lines(generated_path)}
    capture = read_lines(frozen_path)
    assert len(templates) == len(capture) == len({r["rid"] for r in capture}) == 512
    assert len({r["workflow_id"] for r in capture}) == 128
    assert Counter(r["role"] for r in capture) == {role:128 for role in ROLES}
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    rows, fixed_by_role = [], {role:[] for role in ROLES}
    generated_by_role = {role:[] for role in ROLES}
    for ref in capture:
        template = templates[ref["template_id"]]
        fixed = template["fixed_prompt"]
        assert template["role"] == ref["role"] and ref["agent"] == template["agent_id"]
        assert (ref["instance"], ref["stage"]) == (template["instance"], template["stage"])
        assert ref["fixed_prompt_sha256"] == digest(fixed.encode())
        assert ref["prompt"].startswith(fixed+ref["question"])
        question = question_lines[ref["finqa_line"] - 1]
        assert ref["question"] == json.loads(question)["text"] and ref["question_line_sha256"]==digest(question)
        encoded = tokenizer(ref["prompt"], return_offsets_mapping=True, add_special_tokens=True)
        assert encoded["input_ids"] == ref["input_ids"]
        def boundary(characters):
            return next((i for i, (_, end) in enumerate(encoded["offset_mapping"]) if end > characters),
                        len(ref["input_ids"]))
        split = boundary(len(fixed))
        assert 0 < split < len(ref["input_ids"])
        fixed_by_role[ref["role"]].append(tuple(ref["input_ids"][:split]))
        header_end = boundary(len(template["fixed_header"]))
        body_end = boundary(len(template["fixed_header"])+len(template["generated_text"]))
        assert header_end <= body_end <= split
        generated_by_role[ref["role"]].append(tuple(ref["input_ids"][header_end:body_end]))
        rows.append(dict(rid=ref["rid"], role=ref["role"], instance=ref["instance"], stage=ref["stage"],
                         finqa_line=ref["finqa_line"], template_id=ref["template_id"], fixed=split,
                         fixed_header=header_end, generated_body=body_end-header_end,
                         dynamic=len(ref["input_ids"])-split, input=len(ref["input_ids"]),
                         output=len(ref["output_ids"]), stop=ref["finish_reason"]))
    fields = ("fixed", "dynamic", "input", "output")
    indexed = {r["rid"]:r for r in capture}
    arms = {}
    input_fields = ("prompt","input_ids","template_id","fixed_prompt_sha256","question_line_sha256",
                    "role","agent","workflow_id","instance","stage","finqa_line","prompt_sha256")
    for name in ("gpu", "kvflow", "hmm-delivery63", "kvflow-delivery63"):
        path = RUNS / name / "requests.jsonl"
        if not (path.parent/"summary.json").is_file():
            continue
        requests = read_lines(path)
        assert len(requests) == len(indexed) and {r["rid"] for r in requests} == indexed.keys()
        exact = 0
        for row in requests:
            ref = indexed[row["rid"]]
            assert all(row[k] == ref[k] for k in input_fields)
            exact += (row["output_ids"], row["finish_reason"]) == (ref["output_ids"], ref["finish_reason"])
        arms[name] = dict(identical_inputs=len(requests), identical_output_and_stop_as_capture=exact,
                          output_length=summary([len(r["output_ids"]) for r in requests]), sha256=digest(path.read_bytes()))
    result = dict(source_questions_sha256=digest(question_path.read_bytes()),
                  generated_templates_sha256=digest(generated_path.read_bytes()), captured_requests_sha256=digest(frozen_path.read_bytes()),
                  tokenizer_sha256=digest((MODEL/"tokenizer.json").read_bytes()), requests=len(rows),
                  fixed_dynamic_definition="BOS is fixed. The first token crossing or following the variable text boundary starts the dynamic suffix.",
                  plot_note="128 workflows · 512 generated prompts\nMeasured on the original graph capture",
                  summary={key:summary([r[key] for r in rows]) for key in fields},
                  by_role={role:{key:summary([r[key] for r in rows if r['role']==role]) for key in fields} for role in ROLES},
                  prefix_sharing=dict(all=prefix_sharing([s for group in fixed_by_role.values() for s in group]),
                                      by_role={role:prefix_sharing(group) for role,group in fixed_by_role.items()},
                                      generated_body_only_by_role={role:prefix_sharing(group) for role,group in generated_by_role.items()}),
                  frozen_arms=arms, rows=rows)
    (HERE/"lengths.json").write_text(json.dumps(result, indent=2, ensure_ascii=False)+"\n")
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
