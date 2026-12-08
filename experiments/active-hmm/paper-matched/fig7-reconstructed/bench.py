"""Run one natural capture or a common frozen PEER arm against a fresh local or supplied service."""
import argparse
from contextlib import nullcontext
from itertools import combinations
import json
from pathlib import Path
import sys

from transformers import AutoTokenizer

from workflows import HERE,ROOT,DATA,READ,ROLES,old,instances,read_templates,frozen_rows,run_lanes,serializable
sys.path.insert(0,str(HERE.parent/"fig7-128"))
import run as service_runner


CANDIDATE=ROOT/"runtime/kvflow-hmm-delivery"
REV="c97fc50b9fa01a24f488b80db6ca5bd957a4d84c"
POLICIES={"calibrate":"gpu","capture":"kvflow","gpu":"gpu","kvflow":"kvflow","hmm-role":"hmm","hmm-delivery63":"hmm",
          "kvflow-delivery63":"kvflow","natural-hmm":"hmm"}


def fit(calibration,model):
    # The data-dependent arguments of this training function are only calibration completions and its destination.
    rows=[json.loads(l) for l in calibration.open()];seq={}
    for r in rows:
        assert r["workflow_id"].startswith("peer-gen-cal-") and r["finqa_line"] is None and len(r["output_ids"])==1
        values=seq.setdefault(r["workflow_id"],[])
        assert r["stage"]==len(values)
        values.append(r["agent"])
    assert len({r["rid"] for r in rows})==len(rows) and all(len(agents)==4 for agents in seq.values())
    fitted=old.renderer.AgentDistanceHMM.fit(seq.values(),clones=2,iterations=20)
    fitted.save(model,metadata=dict(training_sha256=old.digest(calibration.read_bytes()),workflow_ids=list(seq),
                observed=len(rows),features=["observed completed agent IDs in instance order"],clones=2,iterations=20,
                question_set="independent fictional calibration questions",test_inputs_or_outputs_used_by_fitter=False))


def uses_verifier(args):
    # Keep the optional natural Llama arm on the same decoder as the frozen delivery arm.
    # The external Qwen PP3 16-workflow comparison uses the role HMM without verification.
    return args.mode.endswith("delivery63") or (args.mode=="natural-hmm" and args.model_dir.resolve()==old.MODEL)


def check_config(cfg,args,policy):
    assert Path(cfg["model_path"]).resolve()==args.model_dir.resolve() and cfg["context_length"]==args.context
    assert cfg["max_running_requests"]==args.lanes and cfg["dtype"]=="bfloat16"
    assert cfg["enable_hierarchical_cache"]==(policy!="gpu")
    assert bool(cfg.get("hmm_cache_model"))==(policy=="hmm")
    if policy!="gpu":assert cfg["enable_holding"] and not cfg["disable_prefetch"]
    if policy=="hmm":
        assert cfg.get("hmm_cache_prefix_lookahead")
        assert cfg.get("hmm_cache_host_lookahead")==getattr(args,"host_lookahead",True)
    if uses_verifier(args):
        assert cfg.get("verified_repeat_tokens")==63 and cfg.get("verified_repeat_gate")=="adaptive" and cfg.get("verified_repeat_refresh")
    else:assert not cfg.get("verified_repeat_tokens")


def run(args):
    templates=read_templates()
    tok=AutoTokenizer.from_pretrained(args.model_dir,local_files_only=True)
    cal=args.mode=="calibrate";cap=args.mode=="capture";policy=POLICIES[args.mode]
    cohort=instances(args.lanes,calibration=cal)
    limit=1 if cal else args.output_cap
    out=args.out; model=out/"agent-hmm.json";frozen_path=out/"captured-inputs.jsonl"
    trace_sha=None;frozen=None
    settings=dict(templates_sha256=READ(DATA/"generated-manifest.json")["generated_sha256"],
                  tokenizer_sha256=old.digest((args.model_dir/"tokenizer.json").read_bytes()),model_dir=str(args.model_dir.resolve()),
                  instances=[w["workflow_id"] for w in instances(args.lanes)],context=args.context,
                  cap=args.output_cap,finqa_sha256=old.digest((DATA.parent/"v20240704/FinQA.jsonl").read_bytes()))
    if not (cal or cap):
        manifest=READ(out/"capture-manifest.json")
        assert manifest["settings"]==settings and old.digest(model.read_bytes())==manifest["trained_model_sha256"]
        frozen,trace_sha=frozen_rows(frozen_path,cohort,templates,tok,limit)
        assert trace_sha==manifest["captured_sha256"]
        if args.mode=="natural-hmm":frozen=None
    if cap:
        assert model.exists() and READ(out/"training.json")["settings"]==settings
    folder=out/args.mode;folder.mkdir(parents=True,exist_ok=False)
    if args.url:
        service=nullcontext(args.url.rstrip("/"))
    else:
        assert args.model_dir.resolve()==old.MODEL and args.lanes==128 and args.context==1536, "Use --url for Qwen or custom geometry"
        candidate=policy=="hmm" or args.mode.endswith("delivery63")
        flags=["--disable-overlap-schedule"]
        if uses_verifier(args):flags+=["--verified-repeat-refresh","--verified-repeat-tokens","63","--verified-repeat-gate","adaptive"]
        kwargs=dict(source=CANDIDATE,source_revision=REV) if candidate else {}
        service=service_runner.service(args.device,policy,folder,model,extra_flags=flags,**kwargs)
    with service as url,old.client() as ctl:
        r=ctl.get(url+"/get_server_info",timeout=45);r.raise_for_status();cfg=r.json()
        check_config(cfg,args,policy)
        old.dump(folder/"effective-config.json",cfg)
        log=folder/"server.log" if not args.url else args.server_log
        pos=log.stat().st_size if log else None
        partial={}
        try:
            rows,summary=run_lanes(url,cohort,templates,tok,policy,frozen=frozen,limit=limit,
                                   context=args.context,progress=partial)
        except Exception as exc:
            valid=[r for seq in partial.values() for r in seq]
            old.immutable(folder/"partial-returned.jsonl",serializable(valid))
            old.dump(folder/"failure.json",dict(error=repr(exc),returned_responses_with_ids=len(valid),
                     requested=len(cohort)*4,source_sha256=trace_sha))
            raise
        after=ctl.get(url+"/get_server_info",timeout=60);after.raise_for_status()
        old.dump(folder/"measured-internal-after.json",after.json()["internal_states"])
        old.dump(folder/"measured-internal-before.json",cfg["internal_states"])
        summary.update(test_settings=settings,captured_sha256=trace_sha,original_template_agents=len({r["agent"] for r in rows}))
        if log:
            with log.open("rb") as f:
                pre=f.read(pos).decode(errors="replace");measured=f.read().decode(errors="replace")
            import re
            summary.update(max_observed_decode_batch=max([0,*map(int,re.findall(r"Decode batch. #running-req: (\d+)",measured))]),
                           max_observed_prefill_batch=max([0,*map(int,re.findall(r"Prefill batch. #new-seq: (\d+)",measured))]),
                           native_device_slots=re.findall(r"KV Cache is allocated. #tokens: (\d+)",pre),
                           native_device_host_pairs=re.findall(r"device size: (\d+), host size: (\d+)",pre))
        service_runner.write_run(folder,rows,summary)
    if cal:
        fit(folder/"requests.jsonl",model)
        old.dump(out/"training.json",dict(settings=settings,model_sha256=old.digest(model.read_bytes()),
                  log_sha256=old.digest((folder/"requests.jsonl").read_bytes()),workflows=len(cohort),requests=len(rows)))
    if cap:
        old.immutable(frozen_path,serializable(rows))
        _,trace_sha=frozen_rows(frozen_path,cohort,templates,tok,limit)
        old.dump(out/"capture-manifest.json",dict(settings=settings,captured_sha256=trace_sha,
                 trained_model_sha256=old.digest(model.read_bytes()),mode="natural original graph",requests=len(rows)))
    print(args.mode,summary["group_makespan_s"],summary["concurrent_inflight_http_peak"],flush=True)


def report(out):
    arms={};rows={}
    for arm in POLICIES:
        d=out/arm
        if arm=="calibrate" or not (d/"summary.json").is_file():continue
        s=READ(d/"summary.json")
        rows[arm]={r["rid"]:r for r in (json.loads(line) for line in (d/"requests.jsonl").open())}
        arms[arm]={k:s[k] for k in ("mode","group_makespan_s","mean_workflow_s","workflow_completion_from_release_barrier_s",
                   "concurrent_inflight_http_peak","input_tokens","output_tokens","cached_tokens","graph_updates","graph_http_s")}
        for k in ("max_observed_decode_batch","max_observed_prefill_batch","native_device_slots","native_device_host_pairs"):
            arms[arm][k]=s.get(k)
        cfg=READ(d/"effective-config.json")
        keys=("model_path","dtype","max_running_requests","max_total_tokens","context_length","chunked_prefill_size",
              "tp_size","pp_size","disable_overlap_schedule","disable_cuda_graph","page_size","prefill_attention_backend","decode_attention_backend")
        effective={k:cfg[k] for k in keys}
        if len(arms)==1: common=effective
        assert effective==common
        arms[arm]["host_decimal_gb"]=cfg["hicache_size"] if cfg["enable_hierarchical_cache"] else 0
        before=READ(d/"measured-internal-before.json")[0];after=READ(d/"measured-internal-after.json")[0]
        for name in ("hmm_cache_stats","verified_decode_stats"):
            a,b=before.get(name,{}),after.get(name,{})
            arms[arm][name]={key:b.get(key,0)-a.get(key,0) for key in set(a)|set(b)
                             if isinstance(a.get(key,0),int) and isinstance(b.get(key,0),int)}
        if POLICIES[arm]=="hmm":
            assert arms[arm]["hmm_cache_stats"].get("observations")==len(rows[arm])
    assert len({a["host_decimal_gb"] for a in arms.values() if a["host_decimal_gb"]})<=1
    pairs={}
    for left,right in combinations(arms,2):
        x,y=rows[left],rows[right]
        assert x.keys()==y.keys()
        same_in=same_out=0;bad=[]
        for rid,r in x.items():
            v=y[rid]
            assert all(r[k]==v[k] for k in ("template_id","agent","stage","instance","role"))
            eq=r["input_ids"]==v["input_ids"] and r["prompt_sha256"]==v["prompt_sha256"]
            stop=r["finish_reason"]==v["finish_reason"]
            same_in+=eq;same_out+=stop and r["output_ids"]==v["output_ids"]
            if not (eq and stop and r["output_ids"]==v["output_ids"]):
                first=next((i for i,(a,b) in enumerate(zip(r["output_ids"],v["output_ids"])) if a!=b),None)
                if first is None and len(r["output_ids"])!=len(v["output_ids"]):first=min(len(r["output_ids"]),len(v["output_ids"]))
                bad.append(dict(rid=rid,inputs_equal=eq,stop_equal=stop,first_output_difference=first))
        elapsed=arms[left]["group_makespan_s"]/arms[right]["group_makespan_s"]
        pairs[left+"/"+right]=dict(requests=len(x),inputs_equal=same_in,outputs_and_stops_equal=same_out,
                observed_time_ratio=elapsed,identical_work_speed_ratio=elapsed if same_in==same_out==len(x) else None,mismatch=bad)
    if "gpu" in arms:
        for a in arms.values():
            a["time_normalized_to_gpu"]=a["group_makespan_s"]/arms["gpu"]["group_makespan_s"]
            a["speed_over_gpu_only"]=arms["gpu"]["group_makespan_s"]/a["group_makespan_s"]
    old.dump(out/"comparison.json",dict(arms=arms,pairs=pairs))
    if "gpu" in arms:
        n=len(rows["gpu"]);info=READ(out/"capture-manifest.json")
        lines=["# 生成式 PEER 固定提示的实测结果","",
               f"每臂的 {n//4} 个独立实例各四个阶段，使用 {Path(common['model_path']).name}。每个实例等待自己的上一步模型返回后继续。GPU-only/本臂按整组耗时计算。每臂一个独立测量组。","",
               "| 配置 | 整组秒 | 单实例均值秒 | GPU-only/本臂 | 请求在途峰值 | 真实 decode 批峰值 | 输出 token | 缓存命中 token | 图更新秒 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
        for arm,r in arms.items():
            lines.append(f"| {arm} | {r['group_makespan_s']:.3f} | {r['mean_workflow_s']:.3f} | {r['speed_over_gpu_only']:.3f}× | {r['concurrent_inflight_http_peak']} | {r.get('max_observed_decode_batch')} | {r['output_tokens']} | {r['cached_tokens']} | {r['graph_http_s']:.3f} |")
        lines+=["","| 配对 | 输入相同 | 全部输出 token 和停止相同 | 同输入输出耗时比 |","|---|---:|---:|---:|"]
        for pair,v in pairs.items():
            ratio=v["identical_work_speed_ratio"];obs=f"{ratio:.3f}×" if ratio is not None else "—"
            lines.append(f"| {pair} | {v['inputs_equal']}/{n} | {v['outputs_and_stops_equal']}/{n} | {obs} |")
        lines+=["",f"捕获 SHA-256 为 {info['captured_sha256']}。冻结组使用相同的提示 token ID；自然组下游包含本臂先前的实际输出，因此单独核对输入。每臂的逐实例时长、图更新时间、解码和 HMM 计数、具体不同请求与首个不同输出位置均保存在对账文件。","",
                "[逐请求和计时对账](comparison.json) · [捕获来源](capture-manifest.json) · [校准来源](training.json)"]
        (out/"RESULT.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=[*POLICIES,"report"]);p.add_argument("--out",type=Path,default=HERE/"runs")
    p.add_argument("--device",type=int,default=2);p.add_argument("--lanes",type=int,default=128)
    p.add_argument("--model-dir",type=Path,default=old.MODEL);p.add_argument("--url");p.add_argument("--server-log",type=Path)
    p.add_argument("--output-cap",type=int,default=64);p.add_argument("--context",type=int,default=1536)
    args=p.parse_args()
    if args.mode=="report":report(args.out)
    else:run(args)
