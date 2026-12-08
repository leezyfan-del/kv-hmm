"""Compare suffix sources on the training FinQA questions and calibration-round inputs only."""
import gzip
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[3]
sys.path.insert(0,str(root/"runtime/kvflow-hmm-verify-reference/python/sglang/srt"))
from hmm_shadow.reference_draft import ReferenceDraft
from hmm_shadow.verified_decode import RepetitionFilter, suffix_period


def counts(calls, reference):
    passes = gains = proposed = 0
    for prompt, outputs in calls:
        stage = ReferenceDraft(prompt) if reference else RepetitionFilter()
        pos = 1
        while pos < len(outputs):
            seen = outputs[:pos]
            stage.update(seen)
            width = min(31,len(outputs)-pos-1)
            draft = []
            if stage.repetitive >= 0.8:
                if reference:
                    draft = stage.block(width)
                else:
                    period = suffix_period(seen,len(seen))
                    if period: draft = (period*width)[:width]
            passes += 1
            proposed += len(draft)
            for t in draft:
                if t != outputs[pos]:
                    break
                pos += 1
                gains += 1
            pos += 1
    return dict(calls=len(calls),proposed=proposed,accepted=gains,target_passes=passes,
                idealized_speedup=(passes+gains)/passes)


def run():
    questions = here.parent.parent/"peer/train/client/requests.jsonl"
    synthetic = here.parent/"fig5/01-gpu/calibration-0-requests.jsonl"
    flow_file = root/"datasets/synthetic/fig5-llama-1024-c64.jsonl.gz"
    with gzip.open(flow_file,"rt") as handle:
        flows = [json.loads(line) for line in handle]
    result={}
    for file in (questions,synthetic):
        calls=[]
        for line in file.read_text().splitlines():
            row=json.loads(line)
            if file==questions:
                assert 1<=row["finqa_line"]<=8
                prompt=row["input_ids"]
            else:
                assert row["round_id"]==0
                flow=flows[row["workflow"]]
                step=flow["runs"][0][row["stage"]]
                prompt=flow["agents"][step["agent"]]+step["suffix"]
                assert hashlib.sha256(json.dumps(prompt,separators=(",",":")).encode()).hexdigest()==row["prompt_sha256"]
            calls.append((prompt,row["output_ids"]))
        result[file.relative_to(root).as_posix()]=dict(sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                       hmm_period=counts(calls,False),hmm_reference=counts(calls,True))
    (here/"training-reference.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
if __name__=="__main__":
    run()
