"""Compare matching, completed real-server trials without conflating speculative and cache policy gains."""
import argparse
import json
from pathlib import Path
import sys

here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/"fig4"))
from run import load_profile


def read(file):
    return json.loads(file.read_text())


def summarize(cohort):
    trials={}
    rows={}
    settings=None
    common_host_gb=None
    for arm in sorted(here.joinpath(cohort).iterdir()):
        if not (arm/"summary.json").is_file():
            continue
        spec=read(arm/"spec.json")
        config=read(arm/"server-config.json")
        launch=read(arm/"launch.json")
        summary=read(arm/"summary.json")
        effective={key:config[key] for key in ("model_path","dtype","context_length","max_total_tokens","max_running_requests",
                   "chunked_prefill_size","page_size","disable_overlap_schedule","disable_cuda_graph","attention_backend",
                   "prefill_attention_backend","decode_attention_backend","sampling_backend","random_seed","tp_size","pp_size")}
        effective.update({key:spec[key] for key in ("source_jsonl_sha256","device","profile","rounds","warmup_per_role")})
        if settings is None: settings=effective
        assert settings==effective
        if arm.name != "gpu":
            assert config["enable_hierarchical_cache"] and config["hicache_size"] == spec["host_gb"]
            if common_host_gb is None:
                common_host_gb = spec["host_gb"]
            assert spec["host_gb"] == common_host_gb
        else:
            assert spec["host_gb"] == 0 and not config["enable_hierarchical_cache"]
        source,_,_,trajectory,_=load_profile(spec["profile"]["profile"])
        reqs=[json.loads(line) for line in (arm/"requests.jsonl").read_text().splitlines()]
        assert len(reqs)==spec["rounds"]*10
        for r,(role,ids,sha) in zip(reqs,[item for round_ in trajectory[:spec["rounds"]] for item in round_],strict=True):
            assert (r["agent"],r["prompt_tokens"],r["prompt_sha256"])==(role,len(ids),sha)
            assert len(r["output_ids"])==source["new_tokens"] and r["finish_reason"]["type"]=="length"
        rows[arm.name]=reqs
        s=read(arm/"internal-after.json")[0]
        trials[arm.name]=dict(series_s=summary["ten_round_series_s"],round_s=summary["round_latency_s"],
                            requests=len(reqs),tokens=summary["generated_tokens"],cached=summary["cached_tokens"],
                            verified_decode=s.get("verified_decode_stats"),hmm=s.get("hmm_cache_stats"),
                            backend=launch["source_commit"])
    pairs={}
    for i,(a,ra) in enumerate(rows.items()):
        for b in list(rows)[i+1:]:
            rb=rows[b]
            assert all(x["rid"]==y["rid"] and x["finish_reason"]==y["finish_reason"] for x,y in zip(ra,rb,strict=True))
            diffs=[dict(rid=x["rid"],index=next(k for k,(u,v) in enumerate(zip(x["output_ids"],y["output_ids"])) if u!=v)) for x,y in zip(ra,rb) if x["output_ids"]!=y["output_ids"]]
            pairs[a+"/"+b]=dict(exact=len(ra)-len(diffs),requests=len(ra),mismatches=diffs,
                                 same_positions=sum(u==v for x,y in zip(ra,rb) for u,v in zip(x["output_ids"],y["output_ids"],strict=True)))
    for arm,data in trials.items():
        data["speedup_over"]={name:other["series_s"]/data["series_s"] for name,other in trials.items()}
    out=dict(settings=settings,arms=trials,pairwise=pairs)
    (here/cohort/"report.json").write_text(json.dumps(out,indent=2)+"\n")
    print(cohort,[(k,round(v["series_s"],3),v["verified_decode"]) for k,v in trials.items()],{k:v["exact"] for k,v in pairs.items()})

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("cohorts",nargs="+")
    for cohort_ in p.parse_args().cohorts:
        summarize(cohort_)
