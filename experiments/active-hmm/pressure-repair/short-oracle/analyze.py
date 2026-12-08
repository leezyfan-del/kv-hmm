"""Rebuild the cold/warm and original graph oracle comparison from recorded replies."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[3] / "scripts"))
from bench_active_hmm import make_workload

PRESSURE = HERE.parent
graph = "01-kvflow"
hmm = "02-hmm"
reference = "pristine-2GB"
arms = [graph, hmm, "03-hmm", "04-kvflow"]
locations = {arm: PRESSURE / "abba" / arm for arm in arms}
locations[reference] = HERE / "graph-2gb/01-kvflow"
streams = {arm: [json.loads(line) for line in (loc / "client/requests.jsonl").read_text().splitlines()]
           for arm, loc in locations.items()}
roles, _, flows = make_workload("branch", "host-pressure", 8)
inputs = {f"{wid}-{stage}": (agent, ids) for wid, steps in flows for stage,agent,ids in steps}
assert all(len(rows) == len(inputs) == 80 for rows in streams.values())
reference_rows = streams[reference]
compared = {}
for left,right in itertools.combinations(streams, 2):
    diffs = []
    matching_tokens = total_tokens = 0
    for a,b in zip(streams[left], streams[right], strict=True):
        rid = a["rid"]
        agent, ids = inputs[rid]
        assert (agent, hashlib.sha256(json.dumps(ids).encode()).hexdigest()) == (a["agent"], a["prompt_sha256"])
        assert all(a[key] == b[key] for key in ["rid", "workflow_id", "agent", "stage", "prompt_sha256", "finish_reason"])
        mismatch_positions = [i for i,(x,y) in enumerate(zip(a["output_ids"], b["output_ids"], strict=True)) if x != y]
        if mismatch_positions:
            diffs.append({"rid": rid, "positions_zero_based": mismatch_positions})
        total_tokens += len(a["output_ids"])
        matching_tokens += len(a["output_ids"]) - len(mismatch_positions)
    compared[f"{left}/{right}"] = dict(exact_requests=80-len(diffs), positional_exact_tokens=matching_tokens,
                                         request_count=80, output_token_count=total_tokens, mismatch=diffs)

def read(path):
    return json.loads(path.read_text())

def short_path(path):
    return str(path.relative_to(PRESSURE))

def provenance(directory):
    loc = directory / "launch.json"
    launch = read(loc)
    return dict(launch=short_path(loc), tree=launch["source_tree"], commit=launch["source_commit"],
                diff_sha256=launch["source_diff_sha256"], gpu=launch["environment"]["CUDA_VISIBLE_DEVICES"],
                host_GB=launch["command"][launch["command"].index("--hicache-size")+1])

def select_scores(sample, position, candidates):
    step = sample["output_token_ids_logprobs"][position]
    result = {str(token): logp for logp,token,_ in step if token in candidates}
    assert len(result) == len(candidates)
    return result

cases = {}
for rid in sorted(set(x["rid"] for x in compared[f"{graph}/{reference}"]["mismatch"] + compared[f"{hmm}/{reference}"]["mismatch"])):
    rows = {a:next(r for r in stream if r["rid"] == rid) for a,stream in streams.items()}
    agent, ids = inputs[rid]
    alternatives = {a: rows[a]["output_ids"] for a in [graph, hmm, reference]}
    pos = next(i for i,tokens in enumerate(zip(*alternatives.values())) if len(set(tokens)) > 1)
    tokens = {v[pos] for v in alternatives.values()}
    samples = []
    for directory in ["fresh-warm-case-0","fresh-warm-case-1","split-half","split-last"]:
        path = HERE / directory / "client/observations.json"
        for s in read(path):
            if s["rid"] != rid:
                continue
            layout = s.get("warm_boundaries")
            if layout is None:
                layout = [512,512] if s["warm"] else []
            samples.append(dict(source=short_path(path), prime_token_counts=layout, cached_tokens=s["cached_tokens"],
                                output_ids=s["output_ids"], selected_token_logprobs=select_scores(s,pos,tokens)))
    for path, device in [(PRESSURE/"flush-native-default/short-disagreements.json","1"),(HERE/"gpu1-protocol-on-gpu0/client/observations.json","0")]:
        for s in read(path):
            if s["rid"] != rid:
                continue
            if "input_sha256" in s:
                assert s["input_sha256"] == rows[reference]["prompt_sha256"]
            prime = s.get("primed", True)
            samples.append(dict(source=short_path(path), device=device, http_rid=s.get("actual_http_rid"),
                                prime_token_counts=[513] if prime else [], includes_unique_sentinel=prime,
                                cached_tokens=s["cached_tokens"], output_ids=s["output_ids"]))
    cases[rid] = dict(agent=agent, input_sha256=rows[reference]["prompt_sha256"], input_len=len(ids),
                      own_prefix_sha256=hashlib.sha256(json.dumps(roles[agent]).encode()).hexdigest(),
                      differing_position_zero_based=pos, pressure_and_reference_outputs=alternatives,
                      run_cached_tokens={a:r["cached_tokens"] for a,r in rows.items()}, probes=samples)
crosslog = (HERE/"gpu1-protocol-on-gpu0/server.log").read_text()
assert "_update_agent_to_last_nodes" in crosslog and "AttributeError: 'NoneType'" in crosslog
diagnostic = dict(provenance={a:provenance(directory) for a,directory in locations.items()},
                  gpu1_provenance=provenance(PRESSURE/"flush-native-default"),
                  gpu0_crossover_provenance=provenance(HERE/"gpu1-protocol-on-gpu0"),
                  comparisons=compared, cases=cases,
                  scope={
                      "all_inputs": "Both repeats of both 1 GB arms and the original 2 GB graph used identical rid/workflow/agent/stage/prompt hashes, equal lengths and finish reasons, verified against make_workload(branch,host-pressure,8).",
                      "cold_warm": "GPU0 original 2 GB code, no graph, fresh process and disjoint initial tokens. Pure 512-token primes were repeated twice. Non-streaming target, explicit rid, logprob_start_len=-1, top 5 plus tracked alternatives.",
                      "gpu1": "GPU1 patched 1 GB code with HMM disabled, flush before every sample, no explicit HTTP rid or workflow, no logprobs, non-streamed. The labeled rid selects the specific 544-token generated input. A 513-token prime used the same 512 prefix and one unique suffix token.",
                      "crossover": "On GPU0 original 2 GB, a single 513-token sentinel prime, no explicit target rid/workflow or logprobs reproduced the GPU1 output on 3-1. The second flush succeeded, but its subsequent tracked-role request crashed in original _update_agent_to_last_nodes. Only the first sample is available from this crossover.",
                      "3-1": "The intact 2 GB graph and 1 GB HMM agree. The pristine original isolated server can reproduce the entire 1 GB graph or HMM output by changing only prefix construction. A third construction yields the same third output on GPU0/GPU1.",
                      "4-0": "Both 1 GB arms coincide. On pristine original code cold generates that sequence; primed generates the alternative 2 GB graph sequence.",
                      "7-5": "The intact 2 GB graph, pristine cold and all measured isolated warm setups agree with the HMM. Isolated warm returned equal first-token logprobs for both choices. No separate isolated construction reproduced the original 1 GB graph sequence. KV equality and causal attribution were not established.",
                      "interpretation": "At the first differing position, the compared runs share the same generated token history. Post-divergence scores depend on different generated histories. Underlying KV values were not compared. The 2 GB full-workflow run is a reference at another capacity, not a ground-truth oracle."})
(HERE/"oracle-result.json").write_text(json.dumps(diagnostic,indent=2)+"\n")
