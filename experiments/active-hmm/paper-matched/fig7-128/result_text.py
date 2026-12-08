"""Describe all five real processes and correctness gates, using their saved measurements."""
from pathlib import Path
import json
import statistics

HERE=Path(__file__).resolve().parent
p=HERE/'runs'
d=json.loads((p/'comparison.json').read_text())
arms=d['arms'];pairs=d['pairs']
labels={'capture':'原图自然捕获','gpu':'SGLang GPU-only 冻结','kvflow':'原 KVFlow 图冻结','hmm':'无图 HMM 冻结','natural-hmm':'无图 HMM 自然'}
assert set(arms)==set(labels)
table=[]
for a,s in arms.items():
    ratio='—' if a not in ('gpu','kvflow','hmm') else f"{s['group_makespan_s']/arms['gpu']['group_makespan_s']:.3f}"
    table.append(f"| {labels[a]} | {s['group_makespan_s']:.3f} | {s['mean_workflow_s']:.3f} | {s['output_tokens']:,} | {s['cached_tokens']:,} | {s['graph_updates']} | {s['max_observed_prefill_batch']}/{s['max_observed_decode_batch']} | {ratio} |")
f=pairs['kvflow/hmm'];n=pairs['capture/natural-hmm'];g=pairs['gpu/hmm']
r=f['by_role']
natural=n['by_role']
evidence={k:s['concurrent_inflight_http_peak'] for k,s in arms.items()}
assert set(evidence.values())=={128}
mark=d['qualified_frozen_group_ratios'].get('kvflow/hmm')
judgment=(f'该配对满足完整正确性门槛，组运行时间比为 {mark:.3f}×。' if mark else
          '冻结臂未通过全部输出与停止原因相同的门槛，因此只能列出观测耗时，无法据此声称改善了图 7 的性能。')
robust=[]
for role in ('planning','executing','expressing','reviewing'):
    robust.append(f"| {role} | {r[role]['same_input']}/128 | {r[role]['same_output_and_stop']}/128 | {natural[role]['same_input']}/128 | {natural[role]['same_output_and_stop']}/128 |")
nrepeat=d['natural_capture_repeated_questions']
stats=json.loads((p/'hmm/internal-after.json').read_text())[0].get('hmm_cache_stats',{})
m=json.loads((p/'capture-manifest.json').read_text())
report=f"""# PEER 原题 128 实例的实际对照

100 道不同的公开 FinQA 题都已参与。前 28 道额外运行一遍，各自拥有独立实例、RID 和实际上下文。每种模式完成 128 个实例、512 个真实请求，HTTP 在途峰值和 GPU decode 批峰值均为 128。模型使用单 RTX 4090 上的 Meta-Llama‑3.1‑8B BF16。原论文在 H100 用动态实例化的角色与指令，本次使用四个官方角色模板。作者的完整逐请求数据和 100 题到 128 个实例的具体扩展规则均未公开。[原论文图 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9) · [模板和题库逐字节核对](cpu-manifest.json)

| 模式 | 整组完成（秒） | 每实例均值（秒） | 输出 token | 缓存命中 token | 图更新 | prefill/decode 峰值 | 冻结组耗时 / GPU-only |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

表末列是计时归一化值。图与 HMM 的三个冻结臂均发送完全相同的 512 条输入，SHA-256 为 {m['immutable_trace_sha256']}。冻结原图与 HMM 只有 **{f['identical_outputs_and_stops']}/512** 个请求输出与停止原因全等。GPU-only 与 HMM 的全等数为 {g['identical_outputs_and_stops']}/512。{judgment} 每种模式各运行一个全新进程、一个完整并发组。当前吞吐受模型数值和调度差异共同影响。[全部逐请求首分歧](runs/comparison.json) · [逐实例完成时间](runs/workflow-latency.csv)

| 角色 | 图/HMM 冻结输入相同 | 图/HMM 冻结输出与停止相同 | 图/HMM 自然输入相同 | 图/HMM 自然输出与停止相同 |
|---|---:|---:|---:|---:|
{chr(10).join(robust)}

自然原图捕获的下游输入均用实际上游输出生成。自然 HMM 对照也使用本臂实际生成的上一步结果，两组输入一致 {n['identical_inputs']}/512，输出与停止一致 {n['identical_outputs_and_stops']}/512。同一自然原图运行中，28 对重复题的规划输入全部相同，只有 {nrepeat['planning']['same_output_and_stop']} 对规划输出全等。产生差异的具体算子无法从这些运行中的 token 和缓存统计唯一确定。独立校准用了 8 道非测试题的 32 次真实调用。HMM 拟合仅接触各训练实例的四个角色 ID。[冻结输入和生成历史](runs/captured-inputs.jsonl) · [校准记录](runs/capture/independent-calibration/requests.jsonl) · [模型与清单](runs/capture-manifest.json)

所有服务均分配 32,768 个设备 KV token（4 GiB）。分层臂各有 6 GB 十进制 host 缓存（45,776 个位置）。初次尝试的 2 GB host 因原生分层协议要求主机容量超过设备而在初始化退出，没有测量请求。正式五个服务使用相同设备预算。图臂按活跃实例的最短可达距离更新全局图；HMM 仅接收角色和独立实例 ID。正式冻结 HMM 结束时的服务端统计包含 {stats.get('observations',stats.get('observed_requests','见原始日志'))} 个观测。[HMM 运行统计](runs/hmm/internal-after.json) · [可复现协议](README.md)
"""
(HERE/'RESULT.md').write_text(report)
