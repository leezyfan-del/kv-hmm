"""Cross-check the ordinary and wide-decoder runs on the same Figure 4 trace."""
import hashlib
import itertools
import json
from pathlib import Path
from report import summarize

HERE = Path(__file__).resolve().parent
COHORTS = ("long8192-b2", "long8192-delivery63")
NAMES = {"gpu":"GPU-only", "kvflow":"KVFlow", "kvflow-period-refresh":"原图 + 周期验证",
         "hmm-period-refresh":"HMM + 周期验证", "kvflow-adaptive-refresh":"原图 + 自适应 HMM 验证",
         "hmm-adaptive-refresh":"HMM + 自适应 HMM 验证"}
def read(file):
    return json.loads(file.read_text())

def main():
    common = None
    records, stats = {}, {}
    for cohort in COHORTS:
        summarize(cohort)
        report=read(HERE/cohort/"report.json")
        if common is None:
            common=report["settings"]
        assert common == report["settings"]
        for arm,data in report["arms"].items():
            folder = HERE/cohort/arm
            spec = read(folder/"spec.json")
            cfg = read(folder/"server-config.json")
            launch = read(folder/"launch.json")
            assert spec["host_gb"] == (0 if arm=="gpu" else 30)
            assert launch["environment"]["CUDA_VISIBLE_DEVICES"] == "2"
            width = cfg.get("verified_repeat_tokens",0)
            name = NAMES[arm] + (f" {width}" if width else "")
            assert name not in stats
            raw = (folder/"requests.jsonl").read_bytes()
            records[name] = [json.loads(x) for x in raw.splitlines()]
            v = data["verified_decode"] or {}
            stats[name] = dict(series_s=data["series_s"], round_s=data["round_s"],
                               source=launch["source_commit"],raw_sha256=hashlib.sha256(raw).hexdigest(),
                               cached=data["cached"],batches=v.get("verified_batches",0),
                               extra=v.get("extra_tokens",0),lag=v.get("lag_proposals",0),
                               reference=v.get("reference_proposals",0))
    assert len(stats)==8
    pairs={}
    for a,b in itertools.combinations(records,2):
        same = pos = 0
        first = []
        for r,s in zip(records[a],records[b],strict=True):
            fields=("rid","round","stage","agent","prompt_sha256","prompt_tokens","finish_reason")
            assert all(r[k]==s[k] for k in fields)
            equal = [u==v for u,v in zip(r["output_ids"],s["output_ids"],strict=True)]
            same += all(equal)
            pos += sum(equal)
            if not all(equal):
                first.append((r["rid"],equal.index(False)))
        pairs[a+" / "+b] = dict(requests=len(records[a]),identical=same,identical_positions=pos,first_differences=first)
    for data in stats.values():
        data["over_graph"] = stats["KVFlow"]["series_s"]/data["series_s"]
        data["over_gpu"] = stats["GPU-only"]["series_s"]/data["series_s"]
    output = HERE/COHORTS[1]/"cross-cohort.json"
    output.write_text(json.dumps(dict(settings=common,stats=stats,pairs=pairs),ensure_ascii=False,indent=2)+"\n")
    lines=["# 8192/256/256 双分支，Llama-3.1-8B","",
           "同一张 RTX 4090、同一份不可变轨迹、十轮各十次串行 HTTP 请求。原图按阶段发送更新，无图策略只读取当前实例与角色。设备池 26,208 槽，层级缓存各有 30 GB 十进制主机空间；GPU-only 只使用同容量设备池。所有臂将真实请求准入上限设为 32，仅有一个真实请求在途。","",
           "| 配置 | 100 请求耗时（秒） | 相对原 KVFlow | 论文口径相对 GPU-only |",
           "|---|---:|---:|---:|"]
    for name,d in stats.items():
        lines.append(f'| {name} | {d["series_s"]:.3f} | {d["over_graph"]:.3f}× | {d["over_gpu"]:.3f}× |')
    good=sum(p['identical']==100 and p['identical_positions']==25600 for p in pairs.values())
    lines+=["",f"所有对照的逐请求输入哈希与停止原因相同，{good}/{len(pairs)} 对具有完全相同的 100 个输出序列和 25,600 个输出 token。每臂一次独立完整系列。宽度 63 是在看到窄验证器结果后加入的探索，论文图 4 的正式模型与硬件为 Qwen2.5-32B 和 H100。","",
            "[完整核对及每轮原始时间](long8192-delivery63/cross-cohort.json) · [首轮预算与数据登记](long8192-b2/design.json) · [宽度 31 全部臂](long8192-b2/report.json) · [宽度 63 对照](long8192-delivery63/report.json)"]
    (HERE/"long8192-b2.md").write_text("\n".join(lines)+"\n")
if __name__ == "__main__":
    main()
