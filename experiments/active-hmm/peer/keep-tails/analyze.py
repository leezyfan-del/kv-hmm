"""Summarize the prespecified cohorts and compare the old cohort's per-request cache reuse."""
import json
import statistics
from pathlib import Path

run=Path(__file__).resolve().parent


def records(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def med(rows, key):
    return statistics.median(row[key] for row in rows)


cohorts={}
metrics=("req_s","output_tokens_s","cached_tokens","prompt_tokens","generated_tokens","graph_mean_ms",
         "step_ttft_p50_ms","step_ttft_p95_ms","ttft_p50_ms","ttft_p95_ms","e2e_p50_ms","e2e_p95_ms")
diagnostics=("mean_decode_ms","p50_request_mean_decode_ms","p95_request_mean_decode_ms","p50_inter_event_ms",
             "p95_inter_event_ms","p99_inter_event_ms","aggregate_token_events")
resources=("cpu_host_busy_pct","cpu_host_psi_some_pct","cpu_cgroup_psi_some_pct","cpu_cgroup_mean_cores")
for name in ("fresh-015-020","replicate-009-014"):
    folder=run/name
    paths=[p for p in sorted(folder.glob("[0-9][0-9]-*")) if (p/"diagnostics.json").exists()]
    if len(paths)<2:
        continue
    a={};b={};cats={}
    for arm in ("kvflow","hmm"):
        dirs=[p for p in paths if p.name.endswith("-"+arm)]
        s=[json.loads((p/"client/summary.json").read_text()) for p in dirs]
        h=[json.loads((p/"diagnostics.json").read_text()) for p in dirs]
        row={k:med(s,k) for k in metrics}
        row.update({k:med(h,k) for k in diagnostics})
        for k in resources:
            row[k]=statistics.median(x["resources"][k] for x in h)
        for k in ("sm_mhz","memory_mhz","power_w","temperature_c","gpu_util_pct","memory_util_pct","load1"):
            row["mean_"+k]=statistics.median(x["resources"][k]["mean"] for x in h)
        cats[arm]=row
    ref=records(paths[0]/"client/requests.jsonl")
    pairs={}
    for p in paths[1:]:
        other=records(p/"client/requests.jsonl")
        comp=[]
        for left,right in zip(ref,other,strict=True):
            if left["rid"]!=right["rid"] or left["question"]!=right["question"]:
                raise ValueError("request sequence differs")
            comp.append(dict(same_prompt=left["input_ids"]==right["input_ids"] and left["prompt"]==right["prompt"],
                             same_output=left["output_ids"]==right["output_ids"] and left["finish_reason"]==right["finish_reason"]))
        pairs[p.name]=dict(requests=len(comp),identical_prompts=sum(c["same_prompt"] for c in comp),
                           identical_outputs_stops=sum(c["same_output"] for c in comp))
    cohorts[name]=dict(runs=[p.name for p in paths],medians=cats,parity_to_first_arm=pairs,
                       candidate_over_original_req_s=cats["hmm"]["req_s"]/cats["kvflow"]["req_s"])
    if name.startswith("replicate"):
        original=records(run.parent/"01-kvflow/client/requests.jsonl")
        trimmed=records(run.parent/"02-hmm/client/requests.jsonl")
        full=records(folder/"02-hmm/client/requests.jsonl")
        changes=[]
        equal=True
        for oldbase,oldhmm,newhmm,newbase in zip(original,trimmed,full,ref,strict=True):
            same=all((row["finqa_line"],row["agent"],row["input_ids"],row["output_ids"],row["finish_reason"])
                     ==(oldbase["finqa_line"],oldbase["agent"],oldbase["input_ids"],oldbase["output_ids"],oldbase["finish_reason"])
                     for row in (oldhmm,newhmm,newbase))
            equal &= same
            hit=[row["cached_tokens"] for row in (oldbase,oldhmm,newbase,newhmm)]
            if len(set(hit))>1:
                changes.append(dict(question=oldbase["finqa_line"],role=oldbase["agent"],original_kvflow=hit[0],
                                    trimmed_hmm=hit[1],repeated_kvflow=hit[2],keep_tails_hmm=hit[3],same_query_result=same))
        cohorts[name]["old_cohort_comparison"]=dict(identical_prompt_and_output_with_old_experiment=equal,
                                                     changed_cache_entries=changes)
(run/"analysis.json").write_text(json.dumps(cohorts,indent=2)+"\n")
for name,c in cohorts.items():
    print(name,c["runs"],c["candidate_over_original_req_s"])
