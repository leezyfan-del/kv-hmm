# KVFlow · NeurIPS 2025 复现工作区

论文研究多智能体工作流中的前缀 KV 缓存管理。工作流告知推理引擎各 agent 距下一次调用还有几步，引擎据此选择驱逐对象，并把即将复用的 KV 从主机内存预取到显卡。实验对象是推理服务与缓存策略，可直接使用已有模型权重。[会议论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7971d31a7d5eb0f1eed2f8f6f368195-Abstract-Conference.html) · [作者实现](https://github.com/PanZaifeng/KVFlow/tree/7ef897eaedc16626a281ccfe0d453fae80251e8f)

## A800 80GB 服务器快速部署与待跑实验

详见 **[A800 80GB 一键部署与运行指南](A800_SETUP_AND_RUN.md)**，包含环境创建、ModelScope 模型下载、对照分支还原与待跑实验清单：

```bash
git clone https://github.com/leezyfan-del/kv-hmm.git && cd kv-hmm
bash scripts/setup_a800_env.sh --conda kvflow-a800
python scripts/download_models_modelscope.py --model all --verify
bash scripts/run_a800_experiments.sh --suite all --device 0 --reps 10
```

## 从仓库检出

`source/KVFlow/` 包含最新 `audit/hsmm-v2` 源码，`source/kvflow-branches.bundle` 保存全部 5 个实验对照分支/提交的完整 Git 历史，`experiments/` 保留已完成报告与待跑实验脚本/数据集/拟合模型。运行 `bash scripts/setup_worktrees.sh` 即可在 `runtime/` 下还原所有精确提交的工作树。

模型权重通过 ModelScope 下载脚本 `scripts/download_models_modelscope.py`（或离线直连脚本 `scripts/weights.py`）按 `configs/models.lock.json` 固定版本下载并校验 SHA-256。环境依赖见 [依赖锁文件](environment/requirements.lock) 和 [一键安装脚本](scripts/setup_a800_env.sh)。

## 在这台机器上运行

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
python scripts/verify.py
python scripts/accept.py Meta-Llama-3.1-8B
```

第一条 Python 命令离线检查依赖、GPU、分词器、所有下载文件的 SHA-256、权重索引与 safetensors 内的张量映射，以及公开数据和合成负载。执行时创建 `records/assets.json`。第二条命令自行启动和回收本次服务进程，每一次运行都新建一个带 UTC 时间戳的实验目录。

其他两个模型使用同一验收入口。Qwen2.5-32B 按 21、22、21 个 Transformer 层分布在三张卡上。单卡 8B 配置和三卡 32B 配置都直接读取 BF16 分片。

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/accept.py Qwen3-8B
CUDA_VISIBLE_DEVICES=0,1,2 python scripts/accept.py Qwen2.5-32B
```

要运行论文图 4 的 4096/32/32 单分支负载，执行以下命令。

```bash
CUDA_VISIBLE_DEVICES=0,1,2 python scripts/accept.py Qwen2.5-32B --profile fig4-4096-32-b1
```

环境使用项目内的 Python 3.12.3、PyTorch 2.8.0+cu128、Transformers 4.56.0 和作者修改的 SGLang 0.5.2rc1。机器提供 NVIDIA 驱动及 CUDA 12.8 工具链。激活脚本会把运行缓存指向 `runtime/` 并启用离线模型加载。安装版本见 [Python 包清单](environment/requirements.lock) 和 [Python 解释器包清单](environment/python-explicit.txt)。

另建虚拟环境时可执行 `bash environment/rebuild.sh <新目录>`。脚本复用项目解释器和本地保存的四个轮包，再直连官方 PyTorch 和 PyPI 下载其余固定版本。当前环境位于 `environment/venv`。[重建脚本](environment/rebuild.sh)

交互调试可以独立启动服务。在另一终端执行第二段命令。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
bash scripts/serve.sh Meta-Llama-3.1-8B kvflow
```

```bash
curl --noproxy '*' -fsS http://127.0.0.1:18081/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"The capital of France is","agent_id":"0","sampling_params":{"temperature":0,"max_new_tokens":8}}'
```

`/generate` 接受自然语言或 token ID。`/v1/update` 接受 agent 到执行距离的映射及其逆映射，十阶段循环的完整调用示例在 `scripts/accept.py`。工作流验收要求每个流水线阶段按顺序收到所有步骤更新，并按节点 ID 匹配提前提交与成功完成的主机到显卡传输。三卡运行时，每个流水线阶段只搬运自己负责的层，记录中的传输总数按阶段累加。

## HMM 主动缓存管理

相同数据集、论文指标与三卡实验的验收条件见[项目目标](GOAL.md)。已测的单工作流、高并发、PEER 与逐 token 一致性结果见[按论文逐图对照](experiments/active-hmm/paper-matched/README.md)。

服务支持用 HMM 在线更新 KV 保留距离、按后继概率预取和限制私有后缀进入共享缓存。训练数据、模型、逐请求输出与原版 KVFlow 的交替对照保存在本机。[主动模式用法](source/KVFlow/python/sglang/srt/hmm_shadow/ACTIVE.md) · [性能报告](experiments/active-hmm/RESULTS.md)

下面的单卡命令使用同一份输入对比原版 KVFlow 与 HMM 缓存加验证式解码，每个配置各发十个真实请求。第二条 Python 命令对每个请求校验实际提示、完整输出 token 和停止原因。`--rounds 10` 可以运行完整的 100 请求。每次复跑使用新的 `--cohort` 名，保留先前的实测记录。

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/verified-decode
python "$d/run.py" --device 0 --profile fig4-4096-32-b2 --cohort local-hmm-check \
    --admission 1 --width 8 --rounds 1 --arm kvflow hmm-adaptive-refresh \
    --candidate-source runtime/kvflow-hmm-delivery \
    --candidate-revision c97fc50b9fa01a24f488b80db6ca5bd957a4d84c
python "$d/report.py" local-hmm-check
```

## HMM 旁路预测

研究原型已接入本地 KVFlow 分支。使用 `--hmm-shadow-log` 采集独立工作流的首次前缀匹配与请求完成事件，增加 `--hmm-shadow-model` 即可在线输出隐状态和下一前缀分布。[运行与数据说明](source/KVFlow/python/sglang/srt/hmm_shadow/README.md) · [实测对照与研究结论](experiments/hmm-shadow-20261208/RESULTS.md) · [同一实例命中相同树节点的两次在线预测](experiments/active-hmm/paper-matched/fig4/phase-prediction.md)

## 目录

| 位置 | 内容 |
| --- | --- |
| `references/` | NeurIPS 正式版 PDF、会议 BibTeX |
| `source/KVFlow/` | 带 Git 历史的作者仓库，原始提交 `7ef897eaedc1`，本地复现分支 `reproduction/rtx4090` 的提交 `1224da8efbd4` |
| `environment/` | 本地 Python、独立 venv、依赖记录、CUDA 扩展轮包、源码补丁 |
| `models/` | 每个模型一个目录，含权重、索引、分词器、配置、许可与模型卡 |
| `datasets/` | PEER 作者公开输入和角色模板，按论文形状生成的可回放 token 轨迹 |
| `configs/` | ModelScope 固定版本与文件哈希，本机显存和服务参数 |
| `scripts/` | 下载、生成数据、校验、启动服务、工作流验收、逐 token 对照 |
| `experiments/` | 运行工作流验收脚本时创建，按次保存请求与结果 |
| `records/` | 运行资源校验脚本时创建 |
| `runtime/` | 启动环境时创建，用于缓存、JIT 编译与临时文件 |

## 模型与实验条件

| 本地目录 | 用途 | ModelScope 版本 |
| --- | --- | --- |
| `models/Qwen2.5-32B` | 论文第 4.1、4.2 节 | [Qwen/Qwen2.5-32B](https://modelscope.cn/models/Qwen/Qwen2.5-32B) · `357d2bb745ac` |
| `models/Meta-Llama-3.1-8B` | 论文第 4.2 节，本机单卡验收 | [LLM-Research/Meta-Llama-3.1-8B](https://modelscope.cn/models/LLM-Research/Meta-Llama-3.1-8B) · `39ef6178f1f1` |
| `models/Qwen3-8B` | 新增模型，供后续横向实验 | [Qwen/Qwen3-8B](https://modelscope.cn/models/Qwen/Qwen3-8B) · `26028140be3e` |

论文以模型系列和规模描述权重，未标明 Instruct 变体或 checkpoint 提交。本项目为两个论文模型选用与文中名称相符的基础版，三套使用发布的 BF16 safetensors。Llama 镜像还提供一套重复的 Meta 原始格式；本项目完整保留推理框架使用的 safetensors 版本。文件级来源和哈希见 `configs/models.lock.json`。

原文的测试平台为单张 H100 80GB。本机有三张 RTX 4090 24GB。各模式统一使用 Triton 做预填充、FlashInfer 做解码。短负载固定 10 个阶段，每阶段 512 个固定 token、32 个动态 token，贪心生成 8 个 token。预热后执行两轮。显卡型号、并行策略、缓存容量和生成长度都会影响延迟，本地计时请与同配置的对照一起使用。[论文第 4 节](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf)

## 源码与可重复性

作者公开仓库同时包含 KVFlow 和后续 ScaleSim。项目使用其中 SGLang 0.5.2rc1 的服务源码。步骤距离的维护位于 `python/sglang/srt/managers/agent_manager.py`，KV 节点的驱逐与回载位于 `python/sglang/srt/mem_cache/hiradix_cache.py`，预取任务分派位于 `python/sglang/srt/managers/scheduler_output_processor_mixin.py`。十阶段确定性循环直接计算每个 agent 的下一次执行距离，并按作者的控制接口发送。公开仓库没有按图 4 至图 7 一键重建全部结果的运行入口，项目外层脚本独立于作者源码。

本地补丁保留在独立文件中。它解除基础模型运行时对 LoRA 池的依赖，使离线冷启动能查询服务状态，修复返回 token ID 混入提示末尾的问题，并将日志写到当前实验。缓存回载完成后，调度器重新匹配设备索引。三卡流水线在各卡持有的层上初始化 attention，并在同一微批次等待当前请求的缓存就绪。原作者的提交仍可单独检出，修改可逐行检查。[本地源码补丁](environment/patches/kv-only.patch)

可用以下命令核对本地差异和按需补齐模型。下载脚本清除代理变量，直接连接 ModelScope 固定版本的官方地址，并跟随其文件分发地址。现有文件通过大小及哈希校验后会被复用。

```bash
git -C source/KVFlow rev-parse HEAD
git -C source/KVFlow diff 7ef897eaedc16626a281ccfe0d453fae80251e8f..HEAD
environment/venv/bin/python scripts/weights.py --model Qwen/Qwen3-8B
```

合成输入的生成规则、随机参数和公开 PEER 数据的范围见 [数据说明](datasets/README.md)。
