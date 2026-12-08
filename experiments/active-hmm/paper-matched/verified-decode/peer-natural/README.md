# PEER 自然文本留出验证

采用 agentUniverse 固定版本的 FinQA 第 27–32 题以及其公开的四个中文角色模板。角色次序为 planning、executing、expressing、reviewing。每臂各自执行全部四步，将模型上一步真实输出放进下一角色的提示。固定参考日为 2024-07-04。每个角色含两个隐状态、共八个隐状态的角色 HMM 训练输入来自第 1–8 题，未读取这六道测试题。[训练模型](../../../peer/peer-agent.json) · [源数据版本及 SHA-256](../../../../../datasets/peer/manifest.json)

脚本依次新启有图 KVFlow、无图 HMM、无图 HMM＋验证解码三个常驻服务。原版每阶段实际调用一次图更新接口。普通 HMM 和 HMM＋验证共用相同推理源码及角色模型。能否触发有后验门槛的周期草稿由每条请求已经生成的自然文本决定。输出文件包含完整提示、原始返回 token 和停止原因，并另外记录每臂启动参数、源码哈希与计数器。每例最多 64 个输出 token，允许提前 EOS。运行前需独占 GPU0。

```bash
source environment/runtime.sh
dest=experiments/active-hmm/paper-matched/verified-decode/peer-natural
python "$dest/run.py" --cohort replay
python "$dest/report.py" --cohort replay
```

[实际留出结果](heldout/RESULT.md) · [逐臂原始结果](heldout/result.json) · [运行脚本](run.py) · [配对校验](report.py)

配套测试使用冻结提交 `6d1f5d52a3010595536ef181dc43321b8f54f62b` 的同请求引用验证器；沿用相同的限制，仅把 gate 设为 `reference`。两个额外服务分别运行无图 HMM 和有图 KVFlow，并独立生成自然文本。

```bash
python "$dest/run.py" --cohort replay --arm hmm-reference kvflow-reference
python "$dest/report.py" --cohort replay
```

初版引用验证改变了三个有相同输入请求的 greedy 输出。真实 B1 与多行写入的反事实诊断和后续临界 KV 重算验证单独记录。[首个分歧的物理 KV 与分数追踪](diagnostic/RESULT.md) · [临界重算与新留出结果](refresh/RESULT.md)
