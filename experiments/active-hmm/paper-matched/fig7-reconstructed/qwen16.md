# Qwen2.5-32B 的 16 路 PEER 对照

论文图 7 含 Qwen/16 与 Llama/128 两组。本机 Qwen 用三张 RTX 4090 以 BF16 按 21/22/21 层切分。16 个独立客户端同时启动，服务端准入 16，每级流水线的单个微批至多 6 条。各阶段预算为 10,240 个 GPU KV token，图驱动与 HMM 分层服务各有 8 GB 十进制主机池。CUDA graph 和调度重叠关闭。运行日志单列 HTTP 在途峰值和实际微批大小。[正式论文图 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9)

按已冻结的模板编号取前 16 个工作流，复用 Llama 组相同的 64 份生成提示文本。Qwen 使用自己的分词器和自己的上游生成结果，独立生成自然捕获文件。每个阶段贪心采样、自然 EOS，上限 64 个输出 token。校准使用独立工作流 ID 和虚构问题，拟合器只读校准完成记录中的角色 ID。计时从共同屏障前至最后一次模型回复。每臂一个新服务和一个完整并发组。

| 顺序 | 协议 |
|---|---|
| 1 | GPU-only 服务执行独立校准，冻结角色 HMM。 |
| 2 | 原图服务自然执行四阶段，冻结全部实际输入和输出记录。 |
| 3–5 | GPU-only、原版 KVFlow、交付版无图角色 HMM 回放完全相同的 64 个提示。 |
| 6 | 另测无图 HMM 的自然执行，每个后继阶段使用本臂实际响应。 |

单卡试验交付版 c97 在三卡时只允许一个真实运行请求。此处使用它派生的 e66c0b4 多请求 PP3 角色缓存模式，启用角色 HMM 保留决策、前缀预取、跨阶段同步检查与原生多请求解码，关闭 host lookahead 和生成验证。原图与 HMM 都使用相同的 64 个稳定 Agent ID。分别核查输入 token、停止原因和所有输出位置，每个有效比值单列相对 GPU-only 和原图的整组时间比。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
python experiments/active-hmm/paper-matched/fig7-reconstructed/qwen16.py
```
