# 图 7 的 Llama / 128 实例 PEER 重建

本地 FinQA.jsonl 共 100 行，各行均为不同的英文问题，角色提示为中文。第 1–100 个工作流依次使用原文件第 1–100 行，第 101–128 个再用第 1–28 行。每份重复题使用新的实例 ID、请求 ID 和私有历史。实例在共同屏障后发送规划，独立等待上一步模型响应后才发送执行、表达和审查。预计 128 个实例共 512 个真实请求。四个角色共用固定上游模板，动态上下文来自各自模型输出。规划输入为 353–391 个 token。[公开问题原文件](https://raw.githubusercontent.com/agentuniverse-ai/agentUniverse/f3d87c7eec2adf10a799a815e76f18965224e54d/dataset/peer_financial_training_dataset/v20240704/FinQA.jsonl) · [数据与模板校验](cpu-manifest.json)

原论文在 H100 的 Llama 设置使用 128 个并发任务，按工作流完成时间相对 SGLang 归一化。在本地单卡 RTX 4090 上使用 Meta-Llama‑3.1‑8B BF16、四次顺序调用、固定 2024‑07‑04 日期、贪心生成、每次最多 64 个 token、自然 EOS。公开材料未提供原作者的 128 个实例分配、每次发送的派生提示、每实例 LLM 创建的角色指令或完整工具检索输出。这里选择重复原题前 28 行并复用四个官方模板，无外部检索或反思重试。这些因素可能改变共享前缀及生成长度。[原论文图 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9) · [上游模板核验](../fig7/upstream-verification.json)

| 模式 | 当次实际使用的下一步输入 | 缓存管理 |
|---|---|---|
| capture | 用本实例当次生成的文本渲染下一角色 | 原 KVFlow 图 |
| gpu | 完整冻结的 capture 输入，每个实例仍逐步等待响应 | GPU-only SGLang |
| kvflow | 同一冻结输入 | 原 KVFlow 图 |
| hmm | 同一冻结输入 | 按实例追踪的在线 HMM |
| natural-hmm，可选 | 用 HMM 臂当次生成的文本渲染下一角色 | 在线 HMM |

捕获结束才用 8 个与题库无交集的自写校准问题另跑 32 次真实角色调用。缓存 HMM 仅拟合该日志的角色顺序。该步骤在 capture 计时外，后续各臂均使用全新服务。基于训练和冻结日志的 SHA-256 生成清单。每条冻结输入都可用真实 tokenizer、原题文字和归档中所属实例的上一步真实输出重新渲染并校验。在冻结臂中，新输出可能与归档不同。报告据 RID 逐项核对输入 token、输出 token 与原始停止原因，并列出分歧位置。[捕获与训练](run.py) · [工作流与核验逻辑](workload.py)

每个服务实际请求并发上限 128、上下文 1,536、设备 KV 32,768 token（4 GiB），分层臂均配置 6 GB 十进制 host 缓存。正式报告分别记录客户端 HTTP 在途峰值、服务器 prefill/decode 实际峰值、组最后一个工作流响应耗时、128 个实例各自的完成时间及平均值。组计时包括图臂初始和自然中间 /v1/update。仅当两臂的 512 个输入、输出、停止原因全等且客户端峰值均为 128 时，才输出已核验的性能比。SGLang 归一化延迟为各臂耗时除以 GPU-only 耗时。设备日志的 128 实际请求上限、128 个客户端同时在途和同一轮有 128 个 GPU decode 行分别核对。[配对报告程序](report.py)

从项目根目录运行。CPU 检查使用真实题库、模板和 tokenizer，模拟返回值，用于检验 512 条自然构造请求和 512 条冻结请求的边界、顺序、同步和损坏追踪拒绝。模拟输出和时间不作为测量。GPU 正式组需要一个已分配的独占设备。runs 目录以创建新文件的方式保存每个进程，避免覆盖前次运行。

```bash
PY=environment/venv/bin/python
EXP=experiments/active-hmm/paper-matched/fig7-128
CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false "$PY" "$EXP/preflight.py"
TOKENIZERS_PARALLELISM=false "$PY" "$EXP/run.py" --device "$DEVICE" --order capture gpu kvflow hmm
"$PY" "$EXP/report.py" "$EXP/runs"
```

预计每进程约 20–40 秒启动和 30–80 秒实测，四进程初估 4–8 分钟。实际并发峰值和输出一致性必须用真实服务日志判断。

首个 2 GB host 配置在初始化时被 KVFlow 拒绝，原生分层协议要求 host 池 token 容量大于 device 池。首次没有测量请求。所有正式分层臂统一改用 6 GB。
