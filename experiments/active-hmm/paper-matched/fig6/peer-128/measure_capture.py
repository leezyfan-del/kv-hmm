"""Audit Figure 6 lengths for 128 concurrent Financial QA workflows using the Figure 7 capture."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import sys

HERE = Path(__file__).resolve().parent
FIG6 = HERE.parent
FIG7 = FIG6.parent/"fig7-128/runs"
sys.path.insert(0, str(FIG6))
from measure import MODEL, questions_file, split_lengths


def sha(data):
    return hashlib.sha256(data).hexdigest()


def load(path):
    raw = path.read_bytes()
    rows = [json.loads(line) for line in raw.splitlines()]
    assert len(rows) == len({r["rid"] for r in rows}) == 512
    return {r["rid"]: r for r in rows}, sha(raw)


def summarize(values):
    return dict(min=min(values), median=statistics.median(values), max=max(values),
                mean=statistics.mean(values), total=sum(values))


def main():
    captured, trace_sha = load(FIG7/"captured-inputs.jsonl")
    manifest = json.loads((FIG7/"capture-manifest.json").read_text())
    assert trace_sha == manifest["immutable_trace_sha256"]
    assert sha(questions_file.read_bytes()) == manifest["source_hashes"]["v20240704/FinQA.jsonl"]
    assert sha((MODEL/"tokenizer.json").read_bytes()) == manifest["tokenizer_sha256"]
    assert len({r['instance'] for r in captured.values()}) == 128
    assert len({r['finqa_line'] for r in captured.values()}) == 100
    assert Counter(r['stage'] for r in captured.values()) == {i:128 for i in range(4)}
    fields = ("fixed","dynamic","input","output")

    rows = []
    for r in captured.values():
        measured = split_lengths(r)
        assert sha(json.dumps(r["input_ids"]).encode()) == r["prompt_sha256"]
        measured.update(input=len(r["input_ids"]), stop=r["finish_reason"],
                        stage=r["stage"], instance=r["instance"], workflow_id=r["workflow_id"])
        assert measured["fixed"] + measured["dynamic"] == measured["input"]
        rows.append(measured)

    arms = {}
    for mode in ("capture","gpu","kvflow","hmm"):
        folder = FIG7/mode
        trace, digest = load(folder/"requests.jsonl")
        assert captured.keys() == trace.keys()
        identical_output_and_stop = 0
        lengths = []
        for measured in rows:
            ref = captured[measured["rid"]]
            run = trace[measured["rid"]]
            assert all(ref[k] == run[k] for k in
                       ("prompt", "prompt_sha256", "input_ids", "question_line_sha256", "agent",
                        "finqa_line","stage","instance","workflow_id"))
            identical = run["output_ids"] == ref["output_ids"] and run["finish_reason"] == ref["finish_reason"]
            if mode == "capture":
                assert identical
            identical_output_and_stop += identical
            # Byte-identical prompt tokens already verified. Confirm its split agrees on this actual arm as well.
            split = split_lengths(run)
            assert split["fixed"] == measured["fixed"] and split["dynamic"] == measured["dynamic"]
            lengths.append(split["output"])
        summary = json.loads((folder/"summary.json").read_text())
        assert summary["input_tokens"] == sum(r["input"] for r in rows)
        assert summary["output_tokens"] == sum(lengths)
        arms[mode] = dict(trace_sha256=digest, same_input_ids_and_split=512,
                          same_output_and_stop_as_capture=identical_output_and_stop,
                          output_length=summarize(lengths))
    result = dict(requests=len(rows), unique_questions=100, workflows=128, immutable_trace_sha256=trace_sha,
                  source_question_sha256=sha(questions_file.read_bytes()), tokenizer_sha256=manifest["tokenizer_sha256"],
                  measurement_source="../../fig7-128/runs/capture", fixed_dynamic_definition=(
                      "BOS counts as fixed. The first token whose end offset passes the first variable template field "
                      "and all following tokens count as dynamic. Output includes all returned tokens."),
                  plot_note="100 questions · 128 workflows · 512 requests\n64-token output limit",
                  summary={key:summarize([r[key] for r in rows]) for key in fields},
                  output_at_cap=sum(r['output']==64 for r in rows),
                  by_role={role:{key:summarize([r[key] for r in rows if r['role']==role]) for key in fields}
                           for role in ('planning','executing','expressing','reviewing')},
                  verified_arms=arms, rows=rows)
    (HERE/"lengths.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    print(json.dumps({k:result[k] for k in ('summary','output_at_cap','verified_arms')},indent=2))


if __name__ == '__main__':
    main()
