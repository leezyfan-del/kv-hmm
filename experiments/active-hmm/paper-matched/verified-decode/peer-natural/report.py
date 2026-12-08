"""Pair native PEER cascades, including token equality and propagation of each response."""
import argparse
from collections import Counter
from itertools import combinations, zip_longest
import json
from pathlib import Path
import statistics


HERE = Path(__file__).resolve().parent
ROLES = ("planning", "executing", "expressing", "reviewing")
ARMS = ("kvflow", "hmm", "hmm-verified", "hmm-reference", "kvflow-reference")


def read(path):
    return json.loads(path.read_text())


def load(directory):
    summary = read(directory / "summary.json")
    samples = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    assert len(samples) == summary["requests"] == 24
    by_rid = {r["rid"]: r for r in samples}
    assert len(by_rid) == len(samples)
    config = read(directory / "server-config.json")
    expected_graph = directory.name in ("kvflow", "kvflow-reference")
    assert summary["graph_updates"] == (24 if expected_graph else 0)
    assert all(config[k] == v for k, v in {
        "dtype":"bfloat16", "hicache_size":2, "enable_hierarchical_cache":True,
        "max_running_requests":32, "max_total_num_tokens":1536, "context_length":1536,
        "page_size":1, "disable_overlap_schedule":True, "disable_cuda_graph":True,
        "prefill_attention_backend":"triton", "decode_attention_backend":"flashinfer"
    }.items())
    if "reference" in directory.name:
        assert config["verified_repeat_gate"] == "reference" and config["verified_repeat_tokens"] == 31
    elif directory.name == "hmm-verified":
        assert config["verified_repeat_gate"] == "hmm" and config["verified_repeat_tokens"] == 31
    assert bool(config.get("hmm_cache_model")) == (not expected_graph)
    eos = read(Path(config["model_path"]) / "generation_config.json")["eos_token_id"]
    eos = {eos} if isinstance(eos, int) else set(eos)
    actual_eos = []
    for row in samples:
        assert row["agent"] == ROLES[row["stage"]]
        if row["stage"]:
            source = by_rid[row["predecessor"]]
            assert source["workflow_id"] == row["workflow_id"] and source["stage"] + 1 == row["stage"]
            assert source["output_text"] and source["output_text"] in row["prompt"]
        if row["last_generated_id"] in eos:
            actual_eos.append(row["rid"])
    spec = read(directory / "spec.json")
    summary.update(source_commit=spec["source"], role_hmm_sha256=None if expected_graph else spec["role_model_sha"],
                   actual_eos_ids=sorted(eos), eos_rids=actual_eos, downstream_text_inclusions=sum(r["stage"] > 0 for r in samples),
                   requests_per_s=len(samples) / summary["elapsed_s"],
                   output_tokens_per_s=summary["output_tokens"] / summary["elapsed_s"],
                   median_generate_s=statistics.median(r["generate_s"] for r in samples))
    return samples, summary


def compare(left, right):
    reasons = Counter()
    different = []
    matched_inputs = matched_outputs = matched_finish = positions = compared = 0
    for a, b in zip(left, right, strict=True):
        assert all(a[k] == b[k] for k in ("rid", "workflow_id", "stage", "agent", "question", "predecessor"))
        same_input = a["input_ids"] == b["input_ids"] and a["prompt"] == b["prompt"]
        same_out = a["output_ids"] == b["output_ids"]
        same_finish = a["finish_reason"] == b["finish_reason"]
        pairs = list(zip_longest(a["output_ids"], b["output_ids"]))
        matched_inputs += same_input
        matched_outputs += same_out
        matched_finish += same_finish
        positions += sum(x == y for x,y in pairs)
        compared += len(pairs)
        if not (same_input and same_out and same_finish):
            causes = []
            if not same_input:
                causes.append("generated_upstream_input_diverged")
            if not same_out:
                causes.append("unequal_output_on_equal_input" if same_input else "unequal_output_on_divergent_input")
            if not same_finish:
                causes.append("finish_reason")
            reasons.update(causes)
            different.append(dict(rid=a["rid"],role=a["agent"],stage=a["stage"],differences=causes,
                first_different_output_position_1based=next((i+1 for i,(x,y) in enumerate(pairs) if x != y),None),
                left_output=a["output_ids"],right_output=b["output_ids"],
                left_input_sha256=a["prompt_sha256"],right_input_sha256=b["prompt_sha256"]))
    return dict(identical_prompt_and_ids=matched_inputs, identical_output_sequences=matched_outputs,
                identical_finish=matched_finish, matching_positions=positions,
                compared_positions=compared, total=len(left), differing_requests=different,
                difference_counts=dict(reasons))


def report(cohort):
    d = HERE / cohort
    samples = {}
    metrics = {}
    measured = [arm for arm in ARMS if (d / arm / 'summary.json').is_file()]
    assert measured[:3] == list(ARMS[:3])
    for arm in measured:
        samples[arm], metrics[arm] = load(d / arm)
    equal = {f"{a}-vs-{b}":compare(samples[a], samples[b])
             for a,b in combinations(measured, 2)}
    ratios = {a:metrics[a]["elapsed_s"]/metrics["hmm-verified"]["elapsed_s"] for a in ARMS[:2]}
    result = dict(workload="FinQA lines 27–32 (inclusive, 1-based), public agentUniverse PEER templates",
                  arms=metrics, comparisons=equal, elapsed_ratio_reference_over_verified=ratios)
    if "kvflow-reference" in measured and "hmm-reference" in measured:
        result["elapsed_ratio_over_hmm_reference"] = {
            name: metrics[name]["elapsed_s"] / metrics["hmm-reference"]["elapsed_s"]
            for name in ["kvflow", "hmm", "hmm-verified", "kvflow-reference"]
        }
    (d / "result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False)+"\n")
    eq = equal["kvflow-vs-hmm-verified"]
    lines = ["# 非流式自然文本 PEER 实验", "",
       "FinQA 第 27–32 题分别运行四角色链。共六个独立工作流、24 次真实请求、18 次同一实例的上游文本注入。每个服务独立生成，并保存每个下游角色实际读入的完整文本和 token ID。", "",
       "| 策略 | 总秒数 | 请求/s | 输出 token/s | 输出 token | 命中 token | EOS / 长度结束 | 图更新总秒数 |",
       "|---|---:|---:|---:|---:|---:|---:|---:|"]
    labels = {"kvflow":"有图 KVFlow","hmm":"无图角色 HMM","hmm-verified":"无图 HMM＋周期验证",
              "hmm-reference":"无图 HMM＋引用验证","kvflow-reference":"有图 KVFlow＋引用验证"}
    for arm in measured:
        label = labels[arm]
        m = metrics[arm]
        lines.append(f"| {label} | {m['elapsed_s']:.3f} | {m['requests_per_s']:.3f} | {m['output_tokens_per_s']:.2f} | {m['output_tokens']} | {m['cached_tokens']} | {len(m['eos_rids'])} / {m['finish_counts'].get('length',0)} | {m['graph_seconds']:.3f} |")
    s = metrics["hmm-verified"]["verified_decode_stats"]
    lines.extend(["", f"KVFlow 耗时除以 HMM＋验证解码耗时为 **{ratios['kvflow']:.4f}×**；单用 HMM 与开启验证解码的耗时比为 **{ratios['hmm']:.4f}×**。"
        f"每臂只计一个串行系列，计时涵盖各次图更新、生成、客户端提示构造及解码。", "",
        f"验证解码实际发起 {s.get('verified_batches',0)} 个批次，提出 {s.get('proposed_tokens',0)} 个草稿 token，"
        f"提交 {s.get('extra_tokens',0)} 个额外 token，触发 {s.get('serial_rechecks',0)} 次普通解码重算；空闲 KV 槽不足 {s.get('no_free_slots',0)} 次。"
        + ("本次周期验证没有触发，表中耗时浮动无法归因于周期草稿。" if not s.get('verified_batches',0) else ""), "",
        f"对照有图 KVFlow，验证解码有 {eq['identical_prompt_and_ids']}/24 个完全相同的下游或首步输入、"
        f"{eq['identical_output_sequences']}/24 个完全相同的输出、{eq['matching_positions']}/{eq['compared_positions']} 个相同输出位置、"
        f"{eq['identical_finish']}/24 个相同结束原因。详细逐请求分歧、每臂 EOS token ID、角色缓存计数及逐臂两两对照均保存在汇总中。", "",
        "同卡 RTX 4090 GPU0、BF16 Meta-Llama-3.1-8B、eager FlashInfer decode、Triton prefill、KV 池 1536 token、2 GB host、page size 1、max-running 32、关闭 overlap。所有请求非流式、串行，贪心且允许 EOS，最多生成 64 token。一条独立单 token 输出用于服务预热。自然文本通过公开模板和本地模型重建，未评估金融回答正确率。", "",
        "[原始结果](result.json) · [KVFlow 请求](kvflow/requests.jsonl) · [HMM 请求](hmm/requests.jsonl) · [验证解码请求](hmm-verified/requests.jsonl) · [复现说明](../README.md)"])
    if "elapsed_ratio_over_hmm_reference" in result:
        ref = metrics["hmm-reference"].get("verified_decode_stats", {})
        gref = metrics["kvflow-reference"].get("verified_decode_stats", {})
        ratios = result["elapsed_ratio_over_hmm_reference"]
        eq_r = equal["kvflow-vs-hmm-reference"]
        eq_m = equal["hmm-reference-vs-kvflow-reference"]
        lines.extend(["", "## 引用验证与配套有图控制", "",
            f"对同一请求已经确认的输出及自身输入执行后缀匹配。分别在无图角色 HMM 和有图 KVFlow 下启用同一版引用验证。KVFlow / 无图引用验证耗时比 {ratios['kvflow']:.4f}×，普通无图 HMM / 无图引用验证 {ratios['hmm']:.4f}×，同一引用验证下有图 / 无图 {ratios['kvflow-reference']:.4f}×。", "",
            "| 策略 | 验证批次 | 提议 token | 额外提交 token | 普通解码重查 | 无临时槽 |",
            "|---|---:|---:|---:|---:|---:|"])
        for label, stats in [("无图＋引用验证",ref),("有图＋引用验证",gref)]:
            lines.append(f"| {label} | {stats.get('verified_batches',0)} | {stats.get('proposed_tokens',0)} | {stats.get('extra_tokens',0)} | {stats.get('serial_rechecks',0)} | {stats.get('no_free_slots',0)} |")
        lines.extend(["",
            f"无图引用验证与原始 KVFlow 的输入完全相同 {eq_r['identical_prompt_and_ids']}/24，输出完全相同 {eq_r['identical_output_sequences']}/24，结束原因一致 {eq_r['identical_finish']}/24。"
            f"两个引用验证臂之间，输入相同 {eq_m['identical_prompt_and_ids']}/24，输出相同 {eq_m['identical_output_sequences']}/24。",
            "",f"原始 KVFlow 与无图引用验证的分歧类型及数量为 `{json.dumps(eq_r['difference_counts'],ensure_ascii=False)}`。"
            + ("差异的首发输入和后续传播由逐请求记录区分，耗时比仅为描述，无法作为逐 token 等价的加速结果。" if eq_r['differing_requests'] else "这一运行中全部输出与下游提示逐一对齐。"),
            "", "[无图引用实际请求](hmm-reference/requests.jsonl) · [有图引用实际请求](kvflow-reference/requests.jsonl)"])
    (d / "RESULT.md").write_text("\n".join(lines)+"\n")
    print("\n".join(lines))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--cohort", default="heldout")
    report(p.parse_args().cohort)
