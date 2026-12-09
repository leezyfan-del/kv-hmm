# Large-VRAM Qwen2.5-32B Experiments Handoff Guide

由于当前本地实验环境为 `2× RTX 4090 24GB`（运行 Llama-3.1-8B 及 3×4090 PP=3 需 3 张卡 / 并发 Qwen-32B 需 ≥80GB 单卡或 3+ GPU），我们将所有已完成架构与算法优化固化在分支 `opt/hsmm-kvcache` 上，并为您准备好了**一键复现与自动合并出图**的完整脚本套件。

---

## 1. 硬件映射与待补实验清单

| 论文对比项 | 模型与配置 | 所需显存/硬件 | 论文 (H100) / 已归档 (3×4090 Codex) | 本次优化分支 (`opt/hsmm-kvcache`) 待补项目 | 预估耗时 |
|---|---|---|---:|---|---:|
| **Fig. 4 (`4096/32/b1`)** | `Qwen2.5-32B` PP=3 | `3× RTX 4090 24GB` | KVFlow `247.7s` (`1.36×` GPU) · Codex Verified `80.7s` (`4.18×` GPU) | `kvflow` / `control` (Pure-Cache HSMM) / `graph-verified` / `verified` (width=63 adaptive) | ~12 min |
| **Fig. 4 (其余 7 个形状)** | `Qwen2.5-32B` PP=3 (`4096/8192 × 32/256 × b1/b2`) | `3× RTX 4090 24GB` 或 `1× H100 80GB` | Paper H100: `1.05×–1.52×` vs GPU | 使用 `--all-fig4` 一键补齐全部 8 组形状 | ~90 min |
| **Fig. 5 (`Qwen 512/20-Task`)** | `Qwen2.5-32B`, 20并发, host≥36GB | `1× H100 80GB` / `H200 141GB` (TP=1) | Paper H100: KVFlow `1.136×` vs GPU | `gpu` / `kvflow` / `hmm-pure` / `hmm-verified` (Batched Verified Decode) | ~25 min |
| **Fig. 5 (`Qwen 1024/10-Task`)** | `Qwen2.5-32B`, 10并发, host≥32GB | `1× H100 80GB` / `H200 141GB` (TP=1) | Paper H100: KVFlow `1.150×` vs GPU | `gpu` / `kvflow` / `hmm-pure` / `hmm-verified` (Batched Verified Decode) | ~20 min |
| **Fig. 7 (`Qwen/16-Task PEER`)** | `Qwen2.5-32B`, 16并发 FinQA | `1× H100 80GB` 或 `3×4090 PP=3` | Paper H100: KVFlow `1.120×`; 3×4090 KVFlow `23.85s` vs GPU `24.44s` | 在 80GB+ 卡上跑 Pure-Cache HSMM（16并发自然文本场景 Pure-Cache 最优） | ~10 min |

---

## 2. 一键执行方式

### 场景 A：您在 **3× RTX 4090 / 3× A6000 (PP=3)** 机器上运行

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
# 1. 先做干跑预检 (不占用 GPU)
bash experiments/active-hmm/final-delivery/large_vram/run_large_vram_experiments.sh --mode pp3 --dry-run

# 2. 跑核心 Fig 4 (fig4-4096-32-b1) 并自动更新总表和图表:
bash experiments/active-hmm/final-delivery/large_vram/run_large_vram_experiments.sh --mode pp3

# 3. 若需一次跑完 Qwen-32B PP=3 全部 8 个 Fig 4 形状:
bash experiments/active-hmm/final-delivery/large_vram/run_large_vram_experiments.sh --mode pp3 --all-fig4
```

### 场景 B：您在 **H100 80GB / H200 141GB (`TP=1, PP=1`)** 单卡大显存机器上运行

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
bash experiments/active-hmm/final-delivery/large_vram/run_large_vram_experiments.sh --mode h100
```

> **重要说明**：在 `3×24GB PP=3` 上，`agent_policy` 的并发请求签名通道受限于 PP=3 串行保护（`pipeline.py` 要求 `max_running_requests=1`），因此并发负载 `Qwen 512/20-Task` 与 `Qwen 1024/10-Task` 的完整 **HSMM + Batched Verified Decode** 需要单卡 ≥80GB (`TP=1`) 才能发挥全部加速比。

---

## 3. 实验结束后自动合并到交付包

`run_large_vram_experiments.sh` 在运行结束时会自动调用：

```bash
/root/miniconda3/bin/python3 experiments/active-hmm/final-delivery/generate_delivery.py --merge-pp3
```

它会自动扫描 `experiments/active-hmm/paper-matched/pp3-verified/opt-hsmm-*` 以及 `experiments/active-hmm/final-delivery/large_vram/results/`，把新测得的 `Qwen2.5-32B` 数据直接填回 `final-delivery/tables/large_vram_qwen32b_pending.csv` 与 `ALL_TABLES.md`，并重绘对比图表！
