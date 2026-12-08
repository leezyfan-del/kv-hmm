# 图 7 的 128 路 FinQA 冻结回放

本地 RTX 4090 单卡、Llama-3.1-8B BF16。按 GPU-only、1224da8 原图、c97fc50 原图与相同验证器、c97fc50 HMM 与相同验证器的顺序，各启动一个新的服务进程。上下文 1536、设备 KV 32768 槽、每个分层缓存臂 6 GB 十进制主机 KV、单卡、128 个服务请求准入、Triton prefill、FlashInfer decode、page 1、eager、重叠调度关闭。每个服务用相同两 token 的单次请求完成冷启动。后两个臂均设置 adaptive 验证、宽度 63 及临界 KV 重算。请求采用贪心、允许自然 EOS、最多输出 64 个 token。

输入取自先前原图捕获的 128 个四角色 PEER 工作流，共 512 条 HTTP 生成请求。冻结输入的十六进制 SHA-256 为 `c368271db59c0e038a00454a8d1dad20d0da23727bb99c4498705b3dbb32d60a`。独立八题的 32 份真实服务日志和冻结角色 HMM 均按捕获清单验证。每个工作流只在刚开始时等待共同放行，此后根据自己的前一步响应继续，实际下游输入取自该实例捕获的原始提示。四个角色各有 128 次调用。每臂记录 HTTP 在途峰值和实际 GPU prefill/decode 峰值，全部配对核对完整输入、输出和停止原因，记录所有首次分歧。[数据、训练与论文差异](../README.md) · [本次 CPU 冻结核验](cpu.json)

c97fc50 的请求内验证只在真实 decode 批量为 1 时尝试。该实验保留 128 路异步工作流及正常合批。计数取共同预热以后与测量之间的服务端差值，保留真实触发次数。主要指标为共同放行前初始图更新至最后一个实例生成返回的组墙钟，以及相对 GPU-only 的归一化时延。四臂各一个冷进程及一个完整并发组。只有全部 512 例输出和停止原因全等的配对才可解释为等输出性能。

从项目根目录运行下列命令。GPU 行需使用已分配的设备，结果保存在全新的输出目录中。

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/fig7-128/delivery63
CUDA_VISIBLE_DEVICES='' python "$d/bench.py"
python -u "$d/bench.py" --run --device 0 --out "$d/runs"
```
