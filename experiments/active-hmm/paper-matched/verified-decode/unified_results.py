"""Compare one delivery configuration across real Figure 4-shaped traces on the local 8B model."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "fig4"))
from run import load_profile

REVISION = "c97fc50b9fa01a24f488b80db6ca5bd957a4d84c"
BASELINE = "1224da8efbd4c75ee84d20815ac171ccb25939d8"
# Original ordinary/GPU denominator cohort and candidate/decoder-control cohort.
COHORTS = {
    "fig4-4096-32-b1": ("short4096-b1-delivery63", "short4096-b1-delivery63"),
    "fig4-4096-32-b2": ("short-b2", "short-b2-delivery63"),
    "fig4-4096-256-b1": ("long-b1-reverse", "long-b1-delivery63"),
    "fig4-4096-256-b2": ("long4096-b2-delivery63", "long4096-b2-delivery63"),
    "fig4-8192-32-b1": ("short8192-b1-delivery63", "short8192-b1-delivery63"),
    "fig4-8192-32-b2": ("short8192-b2-delivery63", "short8192-b2-delivery63"),
    "fig4-8192-256-b1": ("long8192-b1-delivery63", "long8192-b1-delivery63"),
    "fig4-8192-256-b2": ("long8192-b2", "long8192-delivery63"),
}
SERVER_KEYS = ("model_path","dtype","context_length","max_total_tokens","chunked_prefill_size","page_size",
               "max_running_requests","disable_overlap_schedule","disable_cuda_graph","tp_size","pp_size",
               "attention_backend","decode_attention_backend","prefill_attention_backend","sampling_backend","random_seed")

def read(path):
    return json.loads(path.read_text())

def audit(profile, normal, optimized):
    aliases = dict(gpu=(normal,"gpu"), kvflow=(normal,"kvflow"),
                   hmm=(optimized,"hmm-adaptive-refresh"), graph=(optimized,"kvflow-adaptive-refresh"))
    paths = {a:HERE/c/arm for a,(c,arm) in aliases.items()}
    missing=[a for a,path in paths.items() if not (path/"summary.json").is_file()]
    failed={a:read(paths[a]/"failure.json") for a in missing if (paths[a]/"failure.json").is_file()}
    source,_,_,steps,file_sha = load_profile(profile)
    expected = [x for seq in steps for x in seq]
    data, settings, host, raw = {}, None, None, {}
    for a,path in paths.items():
        if a in missing:
            continue
        spec=read(path/"spec.json")
        cfg=read(path/"server-config.json")
        launch=read(path/"launch.json")
        assert spec["profile"]==source and spec["source_jsonl_sha256"]==file_sha
        current = ({k:cfg[k] for k in SERVER_KEYS}, spec["rounds"], spec["warmup_per_role"],
                   spec["device"], spec["gpu_slots"],launch["environment"]["CUDA_VISIBLE_DEVICES"])
        if settings is None:
            settings=current
        assert current==settings and spec["rounds"]==10 and cfg["max_running_requests"]==32
        assert launch["source_commit"]==(BASELINE if a in ("gpu","kvflow") else REVISION)
        if a != "gpu":
            if host is None: host=spec["host_gb"]
            assert cfg["enable_hierarchical_cache"] and cfg["hicache_size"]==spec["host_gb"]==host
        else:
            assert not cfg["enable_hierarchical_cache"] and spec["host_gb"]==0
        if a in ("hmm","graph"):
            assert cfg["verified_repeat_gate"]=="adaptive" and cfg["verified_repeat_tokens"]==63 and cfg["verified_repeat_refresh"]
            assert bool(cfg["hmm_cache_model"]) == (a=="hmm")
        logits=(path/"requests.jsonl").read_bytes()
        raw[a]=[json.loads(s) for s in logits.splitlines()]
        for row,(role,ids,prompt_sha) in zip(raw[a],expected,strict=True):
            assert (row["agent"],row["prompt_tokens"],row["prompt_sha256"])==(role,len(ids),prompt_sha)
            assert len(row["output_ids"])==source["new_tokens"] and row["finish_reason"]["type"]=="length"
        summary=read(path/"summary.json")
        assert summary["graph_updates"]==(100 if a in ("graph","kvflow") else 0)
        data[a]=dict(seconds=summary["ten_round_series_s"],raw_sha256=hashlib.sha256(logits).hexdigest(),
                     source_dir=str(path.relative_to(HERE)),round_s=summary["round_latency_s"])
        if a in ("graph","hmm"):
            state, = read(path/"internal-after.json")
            decoder = state["verified_decode_stats"]
            assert decoder["verified_batches"] > 0 and decoder["extra_tokens"] > 0
            data[a]["verified_decode_stats"] = decoder
            if a == "hmm":
                assert state["hmm_cache_stats"]["observations"] >= len(expected)
                data[a]["hmm_cache_stats"] = state["hmm_cache_stats"]
                trained = Path(cfg["hmm_cache_model"])
                metadata = read(trained)["metadata"]
                assert metadata["test_files_read"] is False
                assert source["seed"] < min(metadata["training_seeds"]) or source["seed"] > max(metadata["training_seeds"])
                data[a]["training"] = dict(metadata, model_sha256=hashlib.sha256(trained.read_bytes()).hexdigest())
    pairs={}
    for a,b in itertools.combinations(data,2):
        identical=positions=0
        issues=[]
        for r,s in zip(raw[a],raw[b],strict=True):
            assert (r["rid"],r["finish_reason"]) == (s["rid"],s["finish_reason"])
            equal=[x==y for x,y in zip(r["output_ids"],s["output_ids"],strict=True)]
            identical += all(equal)
            positions += sum(equal)
            if not all(equal): issues.append([r["rid"],equal.index(False)])
        pairs[f"{a}/{b}"]=dict(identical=identical,positions=positions,first_differences=issues)
    return dict(device=settings[3] if settings else None,host_decimal_gb=host,gpu_slots=settings[4] if settings else None,
                file_sha256=source["sha256"],content_sha256=file_sha,requests=len(expected),
                output_count=len(expected)*source["new_tokens"],arms=data,pairs=pairs,
                pending=[a for a in missing if a not in failed], failed=failed)

def main():
    all_rows={}
    lines=["# 同一个 HMM 配置在图 4 各形状的本地对照","",
           "交付版本 c97fc50 固定角色 HMM、adaptive 生成预测、63 个草稿 token 和临界 KV 重算。原版、GPU-only、原图加同一验证器以及无图 HMM 均回放同一份文件。对照按物理卡、模型、输入、预热、容量、解码内核和准入核验。下表的主指标是一个完整十轮系列的总秒数，每个系列含 100 条请求。论文正式图 4 在 H100 上运行 Qwen2.5-32B，这张表使用单卡 RTX 4090 和 Llama-3.1-8B。",
           "","| 固定 / 动态 / 输出（分支数） | GPU-only 秒 | 原 KVFlow 秒 | 原图加相同验证器 秒 | HMM 组合 秒 | 相对原 KVFlow | 相对 GPU-only | 相同解码器下相对原图 | 输出一致的请求数（HMM / 原版） |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for fixed in (4096,8192):
        for dynamic in (32,256):
            for branches in (1,2):
                profile=f"fig4-{fixed}-{dynamic}-b{branches}"
                row=audit(profile,*COHORTS[profile])
                label=f"{fixed} / {dynamic} / {dynamic}（{branches}）"
                all_rows[profile]=row
                a=row["arms"]
                seconds=[f"{a[k]['seconds']:.3f}" if k in a else ("未完成" if k in row["failed"] else "—")
                         for k in ("gpu","kvflow","graph","hmm")]
                speed=[]
                for compare,ref in (("kvflow/hmm","kvflow"),("gpu/hmm","gpu"),("hmm/graph","graph")):
                    if compare not in row["pairs"]:
                        speed.append("—")
                    elif row["pairs"][compare]["identical"]==row["requests"]:
                        speed.append(f"{a[ref]['seconds']/a['hmm']['seconds']:.3f}×")
                    else:
                        speed.append("输出有差异")
                pair=row["pairs"].get("kvflow/hmm")
                parity=f"{pair['identical']}/{row['requests']}" if pair else "—"
                lines.append(f"| {label} | "+" | ".join(seconds+speed+[parity])+" |")
    lines += ["","相对 GPU-only 一列采用论文的归一化分母。相同解码器一列给出原图缓存用时除以无图 HMM 缓存用时。原始 JSON 另含每臂来源、十轮耗时、HMM 训练元数据、在线观测数和实际验证计数。单系列内十个工作流的波动与独立重启十个系列的标准差不同。4096/256/256 单分支另有一次反序复测。","",
              "[速度对照图](unified-speedups.png) · [逐臂时间、配置和逐对核验](unified-results.json) · [4096 单分支反序](long-b1-delivery63-reverse/README.md) · [8192 双分支的全部消融](long8192-b2.md)"]
    (HERE/"unified-results.json").write_text(json.dumps(all_rows,ensure_ascii=False,indent=2)+"\n")
    (HERE/"unified-results.md").write_text("\n".join(lines)+"\n")
if __name__=="__main__": main()
