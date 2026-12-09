# A800 80GB 服务器一键部署与待跑实验指南

本指南用于在全新的 **NVIDIA A800 80GB** 服务器（Linux x86_64，CUDA 12.x）上从零复现环境、通过 **ModelScope** 下载权重、还原各对照分支 worktree，并运行所有待补实验。

---

## 1. 拉取项目代码

```bash
git clone https://github.com/leezyfan-del/kv-hmm.git
cd kv-hmm
```

---

## 2. 创建环境与安装依赖

### 方式 A：一键安装脚本（推荐）

支持 Conda（推荐，自动创建 Python 3.12.3 环境并软链到 `environment/venv`）或系统 Python 3.12 `venv`：

```bash
# 使用 Conda 创建名为 kvflow-a800 的环境（默认使用清华 PyPI 镜像 + PyTorch cu128 官方源）
bash scripts/setup_a800_env.sh --conda kvflow-a800

# 或使用系统 Python 3.12 创建 venv：
# bash scripts/setup_a800_env.sh --python python3.12
```

> 若服务器 CUDA 驱动较旧不支持 `cu128`，可通过 `--torch-index https://download.pytorch.org/whl/cu124` 指定对应源；A800（SM80）原生兼容 `cu124` / `cu126` / `cu128`。

### 方式 B：手动逐步安装命令

```bash
# 1. 创建 Conda 环境
conda create -y -n kvflow-a800 python=3.12.3
conda activate kvflow-a800
ln -s "$CONDA_PREFIX" environment/venv

# 2. 升级基础打包工具
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip==24.0 setuptools==80.9.0 wheel==0.45.1

# 3. 安装 PyTorch 2.8.0+cu128
pip install --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128

# 4. 安装全部锁定依赖（含 flashinfer-python==0.3.0, sgl-kernel==0.3.8, transformers==4.56.0, modelscope==1.31.0 等）
grep -Ev '^(#|\s*$|torch==|torchvision==|pip==|setuptools==|wheel==)' environment/requirements.lock > /tmp/req.txt
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple \
    --extra-index-url https://download.pytorch.org/whl/cu128 \
    --prefer-binary -r /tmp/req.txt
pip install -i https://pypi.tuna.tsinghua.edu.cn/simple matplotlib

# 5. 以 editable 模式安装本地 KVFlow (SGLang) 源码
pip install --no-deps --no-build-isolation -e source/KVFlow/python

# 6. 从 git bundle 还原实验所需的 5 个干净对照分支 worktree 到 runtime/
bash scripts/setup_worktrees.sh
```

---

## 3. 使用 ModelScope 下载模型权重

项目共使用 3 个基础/指令模型（全部固定版本与 SHA-256 记录在 `configs/models.lock.json`）：

| 本地路径 | ModelScope 仓库 | 固定 Revision | 磁盘空间 | 对应实验 |
| --- | --- | --- | --- | --- |
| `models/Qwen3-8B` | `Qwen/Qwen3-8B` | `26028140be3e` | ~16 GB | Audit-Remediation 自然语言单工作流与并发实验 |
| `models/Meta-Llama-3.1-8B` | `LLM-Research/Meta-Llama-3.1-8B` | `39ef6178f1f1` | ~16 GB | Fig. 4 / Fig. 5 (64路) / Fig. 7 (128路) |
| `models/Qwen2.5-32B` | `Qwen/Qwen2.5-32B` | `357d2bb745ac` | ~65 GB | Large-VRAM 80GB 单卡 Fig. 4 / Fig. 5 / Fig. 7 |

执行下载与 SHA-256 校验：

```bash
# 下载全部 3 个模型并校验 SHA-256
python scripts/download_models_modelscope.py --model all --verify

# 也可以按需单独下载（例如先跑 Audit 只需两个 8B 模型）：
# python scripts/download_models_modelscope.py --model Qwen3-8B Meta-Llama-3.1-8B --verify
# python scripts/download_models_modelscope.py --model Qwen2.5-32B --verify
```

---

## 4. 还原的 Git Worktree 分支说明

`scripts/setup_worktrees.sh` 会自动从 `source/kvflow-branches.bundle` 在 `runtime/` 下检出 5 个干净且哈希严格一致的 worktree，供各对照实验脚本自动调用：

| 目录 | 分支 / 标签 | Commit | 用途 |
| --- | --- | --- | --- |
| `runtime/kvflow-ab-baseline` | `kvflow-ab-baseline` | `1224da8efbd4` | 原版 KVFlow 冻结基线 |
| `runtime/kvflow-repaired-baseline` | `baseline/kvflow-repaired` | `921212422b54` | 修复高并发 OOM/悬空叶节点崩溃的公平 KVFlow 基线 |
| `runtime/kvflow-opt-hsmm` | `opt/hsmm-kvcache` | `02d2ca5672f1` | Large-VRAM Qwen2.5-32B 80GB 优化版 |
| `runtime/kvflow-hsmm-audited` | `audit/hsmm-v2` | `648af1c9270e` | Audit-Remediation 最终版（多分支 Belady + EM RoleSpec + PLD） |
| `runtime/kvflow-hmm-delivery` | `kvflow-hmm-delivery` | `c97fc50b9fa0` | 早期统一交付版归档对照 |

---

## 5. 运行待跑实验

### 5.1 干跑预检（不占用 GPU）

```bash
bash scripts/run_a800_experiments.sh --suite all --dry-run
```

### 5.2 待跑实验套件 A：Audit-Remediation 全面审计复测（CUDA Graph ON，10 轮正反序交替）

包含 6 组完整基准（对应 `experiments/active-hmm/audit-remediation/SPEC.md`），预构建的 SHA-256 锁定数据集（`workloads/*.json.gz`）和训练集拟合模型（`models/*/{agent_hmm,rolespec}.json`）均已随仓库打包，直接可跑：

1. `nat-qwen3-b4-8192-32`：Qwen3-8B 4分支自然语言金融工作流（8192前缀 / 32输出，10 reps）
2. `nat-qwen3-b4-4096-64`：Qwen3-8B 4分支自然语言金融工作流（4096前缀 / 64输出，10 reps）
3. `nat-peer-qwen3-c32`：Qwen3-8B 32并发多角色 PEER 金融问答（10 reps）
4. `fig5-llama-1024-c64`：Llama-3.1-8B 64并发工作流（使用修复后的 `kvflow-repaired` 公平分母，10 reps）
5. `fig4-8192-32-b2`：Llama-3.1-8B 图 4 8192/32 双分支（CUDA Graph ON 重测，10 reps）
6. `fig7-128`：Llama-3.1-8B 128并发 PEER（CUDA Graph ON 重测，10 reps）

```bash
# 单卡运行全部 Audit 套件（支持 --resume 断点续跑），完成后自动运行 audit_verify.py 与 generate_report.py
nohup bash scripts/run_a800_experiments.sh --suite audit --device 0 --reps 10 > audit_a800.log 2>&1 &
```

> **多卡并行提示**：若服务器有 2 张及以上 A800，可按 `SPEC.md` 拆到 GPU 0 和 GPU 1 并行，总耗时减半：
> ```bash
> source environment/runtime.sh
> # GPU 0
> nohup python experiments/active-hmm/audit-remediation/run_benchmarks.py --device 0 --reps 10 --resume \
>     --suites nat-qwen3-b4-8192-32 fig5-llama-1024-c64 fig4-8192-32-b2 > gpu0_audit.log 2>&1 &
> # GPU 1
> nohup python experiments/active-hmm/audit-remediation/run_benchmarks.py --device 1 --reps 10 --resume \
>     --suites nat-qwen3-b4-4096-64 nat-peer-qwen3-c32 fig7-128 > gpu1_audit.log 2>&1 &
> # 全部完成后运行验收与报告生成：
> python experiments/active-hmm/audit-remediation/audit_verify.py
> python experiments/active-hmm/audit-remediation/generate_report.py
> ```

### 5.3 待跑实验套件 B：Large-VRAM Qwen2.5-32B 单卡 80GB 完整对照（TP=1, PP=1）

在单张 A800 80GB 上补齐 `experiments/active-hmm/final-delivery/large_vram/LARGE_VRAM_TODO.md` 中的全部 Qwen2.5-32B 论文实验，并自动合并表格与重绘图表：

1. **Fig. 4 (`Qwen2.5-32B`)**：全部 8 个形状（`{4096, 8192} × {32/32, 256/256} × {b1, b2}`）
2. **Fig. 5 (`Qwen 512/20-Task` & `Qwen 1024/10-Task`)**：20 并发与 10 并发完整工作流
3. **Fig. 7 (`Qwen/16-Task PEER`)**：16 并发 FinQA 金融问答

```bash
nohup bash scripts/run_a800_experiments.sh --suite qwen32b --device 0 > qwen32b_a800.log 2>&1 &
```

### 5.4 一键全跑（Audit + Qwen2.5-32B）

```bash
nohup bash scripts/run_a800_experiments.sh --suite all --device 0 --reps 10 > all_a800.log 2>&1 &
```

---

## 6. 实验产出位置

- Audit-Remediation 原始结果、验收与汇总报告：
  - `experiments/active-hmm/audit-remediation/runs/`
  - `experiments/active-hmm/audit-remediation/AUDIT_REMEDIATION_REPORT.md`
  - `experiments/active-hmm/audit-remediation/audit-results.json`
- Qwen2.5-32B 80GB 原始结果与合并后的最终图表：
  - `experiments/active-hmm/final-delivery/large_vram/results/a800/`
  - `experiments/active-hmm/final-delivery/tables/` & `figures/`
