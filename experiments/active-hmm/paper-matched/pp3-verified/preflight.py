"""Validate immutable PP3 input and archived correctness-oracle identity on CPU."""
import json
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"fig4"))
from run import load_profile

config,agents,stages,prepared,sha=load_profile("fig4-4096-32-b1")
oracle=HERE.parent/"pp3/series-10240/kvflow"
spec=json.loads((oracle/"spec.json").read_text())
rows=[json.loads(line) for line in (oracle/"requests.jsonl").read_text().splitlines()]
assert spec["profile"]==config and sha==spec["source_jsonl_sha256"]
assert len(rows)==100 and len(prepared)==10
for i,row in enumerate(rows):
    r,s=divmod(i,10)
    role,ids,h=prepared[r][s]
    assert row["rid"]==f"{config['profile']}-invocation-{r+1}-stage-{s+1}"
    assert row["agent"]==role and row["prompt_sha256"]==h and row["prompt_tokens"]==len(ids)
    assert len(row["output_ids"])==32 and row["finish_reason"]=={"type":"length","length":32}
data=dict(rows=len(rows),roles=len(agents),rounds=len(prepared),immutable_input_sha256=sha,
          archived_output_tokens=sum(len(r["output_ids"]) for r in rows),reference_backend=spec["backend"],
          gpu_per_stage=spec["gpu_token_budget_per_stage"],host_gb_per_stage=spec["host_decimal_gb_per_stage"])
(HERE/"cpu-input.json").write_text(json.dumps(data,indent=2)+"\n")
