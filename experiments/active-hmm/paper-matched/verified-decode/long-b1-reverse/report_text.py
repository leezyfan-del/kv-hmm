"""Render the registered reverse cohort after analyzing all nine independent processes."""
from pathlib import Path

import run


def render():
    report = run.read(run.HERE/'cross-cohort.json')
    values = report['new_metrics']
    names = {'hmm-period-refresh':'HMM 缓存 + 修复后的周期验证', 'gpu':'GPU-only SGLang','kvflow':'原图 KVFlow'}
    dat = report['all_nine_run_pairs']
    def pair(a,b):
        return dat.get(f'{a} vs {b}', dat.get(f'{b} vs {a}'))
    table = []
    clocks = []
    for k in run.ORDER:
        s = values[k]
        measured=s['hardware']
        table.append(f"| {names[k]} | {s['elapsed_s']:.3f} | {s['mean_workflow_s']:.3f} ± {s['sample_sd_s']:.3f} | "
                     f"{s['speedup_vs_gpu']:.4f}× | {s['speedup_vs_graph']:.4f}× | {s['cached_tokens']:,} |")
        clocks.append(f"| {names[k]} | {s['clock_samples']} | {measured['sm_mhz']['median']:g} "
                      f"({measured['sm_mhz']['min']:g}–{measured['sm_mhz']['max']:g}) | "
                      f"{measured['mem_mhz']['median']:g} | {measured['power_w']['median']:.1f} | {measured['temp_c']['median']:g} |")
    table='\n'.join(table)
    clocks='\n'.join(clocks)
    a,b=report['first_then_repeat_hmm_over_kvflow']
    pooled=report['ratio_of_two_process_medians']
    matched=report['complete_exact_pairs']
    ng,nk,nh = ('reverse/gpu','reverse/kvflow','reverse/hmm-period-refresh')
    initial=run.read(run.BASE/'report.json')
    legacy=initial['arms']
    def parity(a,b):
        data=pair(a,b)
        return f"{data['exact_sequences']}/100 条完整序列、{data['equal_positions']:,}/25,600 个位置"
    message=f"""# 4096/256/256 单分支复测与 GPU-only 分母

三次新进程在同一张 RTX 4090（物理 GPU1）依次执行 HMM 缓存加修复周期验证、GPU-only、原图 KVFlow。每个进程先将十个角色前缀各预热两次，再执行原文件十轮、每轮十个串行阶段，共 100 个请求、25,600 个生成 token。完整输入 SHA-256、停止原因、硬件 UUID 与历史六次请求文件均已核实。GPU-only 从同协议原版源码单独启动。[预登记条件和历史哈希](design.json) · [全部跨进程核验](cross-cohort.json)

| 按本轮执行顺序 | 十轮总时间，秒 | 单轮均值 ± 样本标准差，秒 | 相对本轮 GPU-only | 相对本轮原图 KVFlow | 命中 token |
| --- | ---: | ---: | ---: | ---: | ---: |
{table}

上述速度均用两臂十轮总时相除。本轮 HMM 和原图的输出比较结果为{parity(nh,nk)}；HMM 与 GPU-only 为{parity(nh,ng)}，原图与 GPU-only 为{parity(nk,ng)}。

## 两次独立原图/HMM 对照

首轮原图 {legacy['kvflow']['series_s']:.3f} 秒、HMM 加修复验证 {legacy['hmm-period-refresh']['series_s']:.3f} 秒，观察到 **{a:.4f}×**；本轮分别为 {values['kvflow']['elapsed_s']:.3f} 秒和 {values['hmm-period-refresh']['elapsed_s']:.3f} 秒，观察到 **{b:.4f}×**。首轮先原图后 HMM，本轮先 HMM 后原图。两种策略各两个独立进程，各自取中位数的比为 **{pooled:.4f}×**。GPU-only 在这一长输出数据上有一个完整进程。修复周期验证器配合原图在历史首轮为 {legacy['kvflow-period-refresh']['series_s']:.3f} 秒，同解码器原图/HMM 的首轮时间比为 {legacy['hmm-period-refresh']['speedup_over']['kvflow-period-refresh']:.4f}×。[早期六臂拆解与修复](../long-b1.md)

六个历史进程和三个新进程共有 36 对逐请求比较，其中 {matched} 对的全部 25,600 个位置一致。历史两种未刷新周期验证在同一条请求上产生过偏差。这两次旧运行仍收录于审计。相同配置跨新旧进程，HMM 的输出匹配为{parity('first/hmm-period-refresh',nh)}；原图匹配为{parity('first/kvflow',nk)}。[9 个进程逐对明细](cross-cohort.json)

## 同设备与记录范围

各臂采用 BF16、eager、关闭 overlap schedule、FlashInfer decode、单 GPU 13,920 个 KV 槽、单序列贪心生成、每步恰好 256 个输出 token。各层级缓存臂提供 12 GB 主机 KV，GPU-only 使用 GPU 前缀缓存。数据来自按论文规格重建的固定种子合成轨迹，模型为 Llama-3.1-8B；论文 Figure 4 使用 Qwen2.5-32B/H100。用同机 GPU-only 归一化遵循相同分母定义。不同模型、设备和未独立留出的合成输入限制了外推。

按大约一秒一次采样，取客户端创建正式请求记录至生成汇总文件之间的数据。表内 SM 时钟为中位数和范围，其余为中位数。每个采样文件还保留主机 CPU 压力。这些观察无法消除顺序或整机负载的全部影响。

| 臂 | 近似计时窗口采样数 | SM MHz | 显存 MHz | 功率 W | 温度 °C |
| --- | ---: | ---: | ---: | ---: | ---: |
{clocks}

[HMM 遥测](hmm-period-refresh-hardware.jsonl) · [GPU-only 遥测](gpu-hardware.jsonl) · [原图遥测](kvflow-hardware.jsonl) · [逐轮原始时间](report.json)
"""
    (run.HERE/'README.md').write_text(message)


if __name__=='__main__':
    render()
