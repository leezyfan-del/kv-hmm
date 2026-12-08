"""Audit held-out PEER arms by question, prompt, role, output tokens and serving budget."""
import hashlib
from collections import Counter,defaultdict
import itertools
import json
import statistics
import sys
from pathlib import Path

run=Path(__file__).resolve().parent
keys=("model_path","dtype","random_seed","context_length","max_total_tokens","max_running_requests",
      "chunked_prefill_size","hicache_size","hicache_mem_layout","hicache_write_policy",
      "enable_holding","evict_pri_level","load_ahead_step","disable_cuda_graph",
      "decode_attention_backend","prefill_attention_backend","tp_size","pp_size")
rows={}
configs={}
stats={}
for d in sorted(run.glob("[0-9][0-9]-*")):
    client=d/"client"
    if not (client/"summary.json").is_file():
        continue
    rows[d.name]=[json.loads(x) for x in (client/"requests.jsonl").read_text().splitlines()]
    cfg=json.loads((client/"server-config.json").read_text())
    configs[d.name]={k:cfg[k] for k in keys}
    stats[d.name]=json.loads((client/"summary.json").read_text())

pairs=[]
for left,right in itertools.combinations(rows,2):
    differences=[]
    equal_prompt=equal_tokens=equal_both=0
    for a,b in zip(rows[left],rows[right],strict=True):
        if (a["rid"],a["agent"],a["question"])!=(b["rid"],b["agent"],b["question"]):
            raise ValueError("Different question or role sequence")
        prompt=a["input_ids"]==b["input_ids"] and a["prompt"]==b["prompt"]
        output=a["output_ids"]==b["output_ids"] and a["finish_reason"]==b["finish_reason"]
        equal_prompt+=prompt
        equal_tokens+=output
        equal_both+=prompt and output
        if not (prompt and output):
            first=next((i+1 for i,(x,y) in enumerate(zip(a["output_ids"],b["output_ids"])) if x!=y),None)
            differences.append(dict(rid=a["rid"],same_prompt=prompt,same_output=output,
                                    first_different_output_token=first))
    pairs.append(dict(left=left,right=right,total=len(rows[left]),equal_prompts=equal_prompt,
                      equal_token_sequences_and_stop=equal_tokens,equal_both=equal_both,
                      disagreements=differences))
if not pairs:
    raise SystemExit("need at least two complete arms")

raw=[json.loads(x) for x in (run/"train/client/requests.jsonl").read_text().splitlines()]
train={r["finqa_line"] for r in raw}
test={r["finqa_line"] for arm in rows.values() for r in arm}
assert train.isdisjoint(test)
summary={}
for arm in ("kvflow","hmm"):
    subset=[row for k,row in stats.items() if k.endswith("-"+arm)]
    summary[arm]={m:statistics.median(row[m] for row in subset) for m in (
        "req_s","output_tokens_s","ttft_p50_ms","ttft_p95_ms","e2e_p50_ms","e2e_p95_ms",
        "step_p50_ms","step_p95_ms","step_ttft_p50_ms","step_ttft_p95_ms",
        "graph_mean_ms","cached_tokens","prompt_tokens","generated_tokens")}
cross=[p for p in pairs if p["left"].split("-")[1]!=p["right"].split("-")[1]]
same_budget=all(cfg==next(iter(configs.values())) for cfg in configs.values())
same_tokens=all(p["equal_both"]==p["total"] for p in cross)
answer=dict(validated_workflow_rows={"train":sorted(train),"held_out":sorted(test)},
        train_raw_http_sha256=hashlib.sha256((run/"train/client/requests.jsonl").read_bytes()).hexdigest(),
        same_serving_budgets=same_budget,cross_arm_full_input_output_parity=same_tokens,
        metrics_eligible_for_equal_output_comparison=same_budget and same_tokens,
        runs=list(rows),pairwise_parity=pairs,median_of_run_metrics=summary,
        lengths_and_termination={k:{s:v[s] for s in ("min_prompt","max_prompt","finish_types")}
                                 for k,v in stats.items()})
# Compare next-role accuracy on the real held-out serial traces with the
# observed first-order role transition table fit to the training set alone.
sys.path.insert(0, str(run.parents[2]/"runtime/kvflow-hmm-template/python/sglang/srt"))
from hmm_shadow.agent_policy import AgentDistanceHMM
model=AgentDistanceHMM.load(run/"peer-agent.json")
counts=defaultdict(Counter)
for group in itertools.groupby(raw,key=lambda r:r["workflow_id"]):
    seq=[r["agent"] for r in group[1]]
    for left,right in zip(seq,seq[1:]):
        counts[left][right]+=1
next_role=model.first_hit_tables(1)[0]
total=hmm_correct=first_correct=0
for group in itertools.groupby(next(iter(rows.values())), key=lambda r:r["workflow_id"]):
    seq=[r["agent"] for r in group[1]]
    posterior=None
    for present,future in zip(seq,seq[1:]):
        posterior=model.update(posterior,present)
        hmm_correct+=model.agents[(posterior @ next_role).argmax()]==future
        first_correct+=counts[present].most_common(1)[0][0]==future
        total+=1
answer["next_role_control"]=dict(heldout_transitions=total,hmm_correct=hmm_correct,
                                  empirical_first_order_correct=first_correct)
(run/"heldout-analysis.json").write_text(json.dumps(answer,indent=2)+"\n")
print(json.dumps({k:answer[k] for k in ("same_serving_budgets","cross_arm_full_input_output_parity",
                                       "runs","median_of_run_metrics")}))
