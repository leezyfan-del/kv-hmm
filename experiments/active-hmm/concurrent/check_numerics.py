"""Compare the first A/B disagreement with clean baseline top-5 probabilities."""
import json
import math
from pathlib import Path

root = Path(__file__).resolve().parent
probes = json.loads((root/"baseline-numerics-isolated/client/logprobs.json").read_text())
ref = {}
for arm in ("01-kvflow", "02-hmm"):
    rows = [json.loads(line) for line in (root/"dag"/arm/"client/requests.jsonl").read_text().splitlines()]
    ref[arm] = {r["rid"]: r["output_ids"] for r in rows}
examples=[]
for rid, one in ref["01-kvflow"].items():
    two = ref["02-hmm"][rid]
    if one == two:
        continue
    t = next(i for i,(l,r) in enumerate(zip(one,two)) if l!=r)
    evidence=[]
    for row in probes:
        if row["rid"]!=rid or row["output_ids"][:t]!=one[:t]:
            continue
        top = row["top_logprobs"][t]
        evidence.append(dict(batch_size=row["size"], warm=row["warm"], chosen=row["output_ids"][t],
                             top5_token_ids_logprobs=top, runnerup_gap_nats=top[0][1]-top[1][1],
                             runnerup_gap_abs_probability=math.exp(top[0][1])-math.exp(top[1][1]),
                             whole_sequence_equals_baseline=(row["output_ids"]==one),
                             whole_sequence_equals_hmm=(row["output_ids"]==two)))
    pairs=[]
    for warm in (False, True):
        same_warm=[r for r in evidence if r["warm"]==warm]
        paired=(any(r["whole_sequence_equals_baseline"] for r in same_warm) and
                any(r["whole_sequence_equals_hmm"] for r in same_warm))
        pairs.append(dict(warm=warm,paired_exact_reproduction=paired))
    examples.append(dict(rid=rid,first_divergent_token_1based=t+1,baseline=one,hmm=two,
                         clean_baseline_configurations=evidence,paired_same_warmth=pairs))
(root/"numerical-comparison.json").write_text(json.dumps(examples,indent=2)+"\n")
print(json.dumps(examples,indent=2))
