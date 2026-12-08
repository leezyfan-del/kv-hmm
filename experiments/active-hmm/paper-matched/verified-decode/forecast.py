"""Causal replay measuring potential reduction in target calls under unit-cost verification."""
import hashlib
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
root = here.parents[3]
sys.path.insert(0,str(root/"runtime/kvflow-hmm-verify-decode/python/sglang/srt"))
from hmm_shadow.verified_decode import RepetitionFilter, suffix_period

def score(outputs, width, gate):
    calls = saved = proposed = batches = 0
    for output in outputs:
        filter_ = RepetitionFilter()
        end = 1  # prefill emits the first token
        while end < len(output):
            known = output[:end]
            filter_.update(known)
            period = suffix_period(known, end)
            count = min(width, len(output)-end-1)
            calls += 1
            if period and count and (not gate or filter_.repetitive >= 0.8):
                batches += 1
                proposed += count
                for i in range(count):
                    if period[i%len(period)] != output[end]:
                        break
                    saved += 1
                    end += 1
            end += 1
    return dict(decode_steps=calls+saved,unit_cost_target_calls=calls,proposed=proposed,
                verification_batches=batches,accepted=saved,idealized_decode_only_ratio=(calls+saved)/calls)

def main():
    results={}
    for inputs in ["pp3/series-10240/kvflow/requests.jsonl","fig4/runs-8b/fig4-4096-32-b1/01-kvflow/requests.jsonl",
                   "fig4/runs-8b/fig4-4096-32-b2/01-kvflow/requests.jsonl","fig4/runs-8b/fig4-8192-32-b1/01-kvflow/requests.jsonl",
                   "fig5/02-kvflow/heldout-1-requests.jsonl","fig7/runs-8b/02-kvflow/requests.jsonl"]:
        file=here.parent/inputs
        outputs=[json.loads(line)["output_ids"] for line in file.read_text().splitlines()]
        results[inputs]=dict(file_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),requests=len(outputs),
                             hmm=score(outputs,31,True),period=score(outputs,31,False))
    (here/"forecast.json").write_text(json.dumps(results,indent=2)+"\n")
if __name__=="__main__":
    main()
