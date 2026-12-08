"""Replay finalized greedy outputs to count causal proposals before real HTTP measurements."""
import hashlib
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(ROOT/"runtime/kvflow-hmm-lag-draft/python/sglang/srt"))
sys.path.insert(0, str(HERE.parent/"fig4"))
from hmm_shadow.lag_draft import LagDraft
from hmm_shadow.reference_draft import ReferenceDraft
from run import load_profile

def evaluate(rows, use_lags):
    calls = accepted = periodic = reference = 0
    for prompt, seq in rows:
        ref = ReferenceDraft(prompt)
        lag = LagDraft(128256)
        t = 1
        while t < len(seq):
            width = min(31, len(seq)-t-1)
            seen = seq[:t]
            draft = []
            if use_lags and width:
                lag.update(seen)
                draft = lag.block(width)
                periodic += bool(draft)
            if not draft and width:
                ref.update(seen)
                if ref.repetitive >= 0.8:
                    draft = ref.block(width)
                    reference += bool(draft)
            calls += 1
            for word in draft:
                if word != seq[t]:
                    break
                t += 1
                accepted += 1
            t += 1
    return dict(ideal_target_calls=calls, matching_draft_tokens=accepted, lag_blocks=periodic,
                reference_blocks=reference, unit_cost_ratio=(calls+accepted)/calls)

if __name__ == "__main__":
    archive = HERE/"long-b1/kvflow/requests.jsonl"
    source, _, _, steps, file_sha = load_profile("fig4-4096-256-b1")
    records = [json.loads(x) for x in archive.read_text().splitlines()]
    samples = []
    for (role, prompt, digest), rec in zip((row for round_ in steps for row in round_), records, strict=True):
        assert rec["prompt_sha256"] == digest and rec["agent"] == role
        samples.append((prompt, rec["output_ids"]))
    result = dict(input_jsonl_sha256=file_sha, output_archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                  requests=len(records), width=31, reference=evaluate(samples,False), adaptive=evaluate(samples,True),
                  interpretation="Causal agreement under unit target-pass cost. Omits numeric rejection, KV capacity and wall time.")
    (HERE/"lag-forecast.json").write_text(json.dumps(result,indent=2)+"\n")
    print(result)
