# PEER 四阶段单批并发评估

本地回放使用 Meta-Llama-3.1-8B、16 个独立工作流。每个工作流对应一道不同的 FinQA 原题，依次运行规划、执行、表达、审查。正式论文图 7 使用 H100，在 Qwen2.5-32B 上并发 16 个工作流，在 Llama-3.1-8B 上并发 128 个。图中倍率按 GPU-only SGLang 归一。本地 Llama 8B × 16 是补充配置。[KVFlow §4.2 / Fig. 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9)

**题目和提示来源。** 原始 FinQA 第 9–26 行来自锁定版本的 agentUniverse，经上游文件 SHA-256 和单行原始字节核对。四个角色使用同一上游版本的中文模板。锁定提交的 FinQA 文件和四个模板已从官方仓库重新下载，与本地五个文件逐字节一致。已有实验在真实服务中自然生成了 18 题的 72 条请求，后续角色提示消费前一角色的实际回答。准备程序重新渲染文本、校验 token、重新解码输出，并逐条比对原 KVFlow 与 HMM 记录的输入、输出和停止原因。论文另行采样角色和指令并由 LLM 生成提示；这些作者实例化的提示及访问轨迹未公开。HMM 角色模型的训练使用第 1–8 题。 [上游逐字节复核](upstream-verification.json) · [归档来源与校验值](manifest.json) · [18 题冻结记录](all-18.jsonl)

**并发与计时。** 按题号预先选取第 9–24 题，一题只出现一次，保留第 25–26 题未用。16 条首请求同时放行，单个工作流收到当前角色响应后就能发送下一条，各工作流独立推进。所有臂获得逐字相同的冻结输入 token、RID 与采样参数。上限为 64 个输出 token，EOS 可提前终止。并发生成有可能因批形状产生与原串行输出不同的结果。为了保持跨臂负载相同，若出现这种情况，下游仍消费归档中真实生成的前一步内容；报告单独列出输出一致性以及历史上下文仍完全等于自然轨迹的请求数。[实际测量的 16 题与 64 次请求](measured-16.jsonl)

KVFlow 图臂通过服务的全局接口发布各活跃工作流当前位置到四角色的最小距离，只在全局距离改变时更新。HMM 臂收到当前请求的角色和独立工作流 ID。16 个工作流共享服务端 16 个可运行请求位置和 12,288 个设备 KV token。各服务使用新进程，并在计时前各完成同一条无关的两 token 启动请求。组用时从初始图更新和统一放行前到最后一条实际响应收齐，同时保存每题从统一起点到完成的用时、客户端峰值在途数以及服务端日志记录的批大小。四个 GPU 实测臂均完成了 64 条请求，客户端在途与 GPU 解码批大小峰值均为 16。CPU 环回测试只验证传输、同时在途数、请求内容和四阶段先后关系。[CPU 验证](cpu-verification.json)

在项目根目录可复核归档并在已分配的 GPU 上运行。报告同时给出相对 GPU-only 的组用时倍率和平均实例延迟倍率，并报告每两组是否产生相同的 64 个完整输出。

```bash
source environment/runtime.sh
trial=experiments/active-hmm/paper-matched/fig7
CUDA_VISIBLE_DEVICES="" python "$trial/prepare.py"
CUDA_VISIBLE_DEVICES="" python "$trial/verify_cpu.py"
python "$trial/run.py" --device 1 --order gpu kvflow hmm hicache --out "$trial/runs-8b"
python "$trial/report.py" --runs "$trial/runs-8b" --out "$trial/report.json"
```

单次并发组的 HMM 用时为 5.848 秒，原 KVFlow 为 5.794 秒，完整输出与停止原因相同 59/64。两者实际生成的 token 数分别为 3,910 和 3,971。该次测量没有观察到 HMM 整组加速。[各臂测量](report.md) · [逐实例延迟](workflow-latency.csv)
