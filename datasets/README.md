# KVFlow 工作负载

## 合成 token 数据

`synthetic/manifest.json` 列出每个文件的请求数、随机种子、分支数、工作流数、输入输出长度和 SHA-256。每行解压后的 JSON 表示一个独立工作流。`agents` 保存各 agent 的固定 token 前缀，`stages` 保存十个阶段的候选 agent，`runs` 给出每轮实际选择与动态后缀。一次请求的 `input_ids` 等于所选 agent 的前缀拼接该步后缀。预热请求独立于计时样本。

| 文件前缀 | 设计 | 用途 |
| --- | --- | --- |
| `fig4-` | 10 阶段，单工作流，固定前缀 4096 或 8192，动态/输出均为 32 或均为 256，分支数 1 或 2 | 对应论文图 4 的 8 组形状 |
| `fig5-qwen-` | 512 固定 token × 20 工作流，1024 × 10 | 对应论文图 5 的 Qwen 条件 |
| `fig5-llama-` | 512 固定 token × 128 工作流，1024 × 64 | 对应论文图 5 的 Llama 条件 |
| `smoke-4090` | 512 固定、32 动态、8 输出，10 阶段，2 轮 | 本机端到端验收 |

图 5 的动态和输出长度都是 256。本地生成器采用种子 2025，token 从三个词表均支持的区间 [256, 32000) 均匀采样。双分支在同一阶段共享一半固定前缀，等概率选一个分支。这些是本次重建时选取的参数。每份图 4 轨迹包含十轮，用于后续重复计时。各并发工作流使用独立的随机数流。论文没有给出原始随机种子或双分支共享比例。[KVFlow 第 4 节](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf)

在空目录重新运行生成器后，13 个压缩文件和清单与本机对照使用的版本逐字节一致，覆盖图 4 的八种形状、图 5 的四种形状和一个冒烟测试。原实验的逐请求 token 文件仍需作者材料才能验证。[重复生成的哈希记录](synthetic-regeneration.json)

在项目根目录执行以下命令可写出另一套输入，保留现有验收数据。

```bash
environment/venv/bin/python scripts/make_traces.py --seed 2026 --output datasets/synthetic-seed2026
```

## PEER 金融问答

`peer/v20240704/FinQA.jsonl` 存有 100 条原始金融问题，字段为 `text`。规划和表达两个 JSONL 文件各有 10 条可解析的非空记录，分别包含任务拆解和回答生成样例。数量按下载文件逐行解析。`peer/templates/` 保存规划、执行、表达、审阅四个上游中文提示模板。`peer/manifest.json` 记录每个文件的上游路径、字节数和哈希，`peer/LICENSE` 和上游数据说明一并归档。[PEER 论文第 4.1 节](https://arxiv.org/html/2407.06985v1) · [作者发布的数据](https://github.com/agentuniverse-ai/agentUniverse/tree/f3d87c7eec2adf10a799a815e76f18965224e54d/dataset)

KVFlow 图 6、7 还涉及作者随机抽取角色和指令后，由 LLM 生成的各 agent 提示。在作者 KVFlow 仓库的固定提交中，未找到这批实例化提示、抽样顺序及逐请求记录。本项目保留公开问题与模板，验收只读取真实问题做推理与缓存重放。[KVFlow 第 4.2 节](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf)
