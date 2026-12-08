"""Render the completed, three-arm original-model comparison from saved measurements."""
import json
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
load = lambda p: json.loads((HERE/p).read_text())
d=load('full/report.json')
verify=d['verified_s']
orig=d['contemporaneous_kvflow_s']
graph=d['graph_verifier_control']
ctrl=graph['round_s']
assert d['valid_for_comparison'] and graph['correct'] and graph['matches_graph_without_verifier']
combo=load('combined/report.json')
def row(i,l):
    return f"| {i} | "+ " | ".join(f"{x:.3f}" for x in l)+" |"
table="\n".join(row(i+1,x) for i,x in enumerate(zip(orig,ctrl,verify,strict=True)))
report=f"""# Qwen2.5‑32B 三卡验证式解码结果

固定 Fig. 4 B1 合成数据的 10 轮、每轮 10 个请求全部完成。每请求的 4,096 个角色前缀 token、32 个后缀 token 和 32 个实际生成 token 在三臂一致。三个新进程均使用相同 BF16 权重、21/22/21 层划分、相同缓存预算和每角色两次相同预热。原版、新增有图验证器、无图 HMM 加验证器的产生结果逐 token、逐停止原因全等，100/100 个请求及 3,200/3,200 个输出位置一致。三个 arm 各运行一个独立完整系列，顺序为原版、无图候选、有图验证器；两次额外的单轮候选检查没有计入这些系列。[运行清单](full/verified/spec.json) · [完整配对](full/comparison.json)

| 轮次 | 原 KVFlow 图（秒） | 相同图加验证器（秒） | HMM 无图加验证器（秒） |
|---|---:|---:|---:|
{table}
{row('共计',[sum(orig),sum(ctrl),sum(verify)])}
{row('第2–10轮均值',[mean(orig[1:]),mean(ctrl[1:]),mean(verify[1:])])}

原图 KVFlow 与无图候选的端到端时间比为 **{d['kvflow_over_verified']:.3f}×**。归档的 GPU-only 独立历史系列是 {sum(d['historical_gpu_only_s']):.3f} 秒，对候选的时间比为 {d['gpu_only_s_over_verified_s']:.3f}×。原图单独加入相同验证器的时间比为 **{graph['graph_over_graph_verified']:.3f}×**。有图与无图在共用验证器时的端到端时间比为 {graph['graph_verified_over_hmm_verified']:.3f}×。单次非随机化系列无法区分这个差值中的缓存预测、图更新 HTTP 耗时与运行变异。[三臂测量](full/report.json) · [历史 GPU-only](../pp3/series-10240/gpu/summary.json)

有图控制实发 {graph['graph_updates']} 次 /v1/update 并收到 {graph['graph_http_200']} 次 HTTP 200。HMM 的同批请求实发 0 次图更新。三个臂的累计匹配均为 409,600 个前缀 token。每阶段各有 10,240 个真实设备 KV token 和 8 GB 十进制 host 配额。HMM 联合验证器每次最多 9 个虚拟行，但每微批实际只有一个请求。调度器返回的阶段统计记录 {d['stage_counters'][0]['pp_verification_batches']} 个验证批、{d['stage_counters'][0]['pp_proposed_tokens']} 个提议、{d['verified_extra']} 个实际额外 token、{d['stage_counters'][0].get('serial_rechecks',0)} 次回退。有图控制则记录 {graph['counters'][0]['pp_verification_batches']} 个验证批、{graph['extra']} 个额外 token。三个阶段的预填形状顺序相同，每阶 {d['pipeline_log_checks']['prefill_batches_by_stage'][0]} 个，包含预热；周期性解码日志各 {d['pipeline_log_checks']['periodic_decode_logs_by_stage'][0]} 条。PP 签名校验全程启用，零次布局冲突。服务 API 对外仅返回一个阶段的累积计数。[有图控制](full/graph-verified/internal-after.json) · [无图控制](full/verified/internal-after.json) · [已分配缓存](full/verified/pool-sizes.json)

冻结联合交付快照 098f558fe389567e1fc1eeb6c6cf1b0b163aab42 另跑首轮 10 条，耗时 {combo['verified_s'][0]:.3f} 秒，320/320 个 token 与停止原因一致，实际多提交 {combo['verified_extra']} 个 token。最初的独立 pilot 耗时 {load('pilot/report.json')['verified_s'][0]:.3f} 秒。首次 readiness 因环境代理没有启动客户端测量，已修正回环访问并用全新服务重跑，未纳入指标。[联合快照烟测](combined/report.json) · [复现说明](README.md)
"""
(HERE/'RESULT.md').write_text(report)
