# 双分支 HMM 预取与工作流实例入口

单张 RTX 4090 GPU0、Meta-Llama-3.1-8B、BF16、12,576 GPU token、15 GB host。每臂在独立新进程中对 20 个角色的固定提示各预热两次，再依次执行同一份 100 请求文件。每阶段 4096 固定 token、32 动态 token、32 个生成 token，共十阶段、十轮、双分支。两个角色共享其固定前缀的前 2048 个 token。原版带图的计时包含图控制更新。每轮结束后，下个独立实例以新 workflow_id 开始。

计时使用归档的压缩输入，SHA-256 为 `7bd764d56786930ef1b05e62946f5ec32c03d990451a2e7b613e3f0c82f5ad1f`。本地输入依照论文规格生成。基线 `1224da8e`，已有 HMM 取 `2a2850d5`，只读探针 `4c9a0fe`，新策略 `b8e85133`。[实验脚本](run.py) · [数据规格与哈希](../../../../datasets/synthetic/manifest.json)

原策略在当前请求的最后一个 prefill chunk 完成、首 token 产生后，对下一角色候选依次提交回载。第一次提交覆盖共同祖先，第二个角色通常只缺少 2048 私有 token。只读探针对首尾两个时刻读取真实 radix 路径，每段含节点 ID、token 长度和 GPU/加载中/主机状态。探针也记录首次匹配与等待结束。测得旧策略 90 次第二候选全部成功，90 个实例内部后续请求的 4096 token 在到达时均已在 GPU。未命中集中在十个新实例的首步，十次合计暴露约 580 ms 主机回载等待。已覆盖候选从预取提交到实际下次访问的时间中位数约 591 ms。[旧树诊断](existing-tree.jsonl) · [探针源码](../../../../runtime/kvflow-hmm-branch/python/sglang/srt/hmm_shadow/cache_policy.py)

新策略为同一训练模型中的每个隐状态增加“在本次调用后终止”的估计。原有转移矩阵及初始分布均保持逐值一致。训练沿用原图 4 训练集的 320 条独立实例、3200 个角色观测，逐步前向滤波，以每个隐状态的软计数估计结束概率 `(ends + 1)/(visits + 2)`。预测时结合当前角色内的隐状态后验。结束概率至少 0.85、原有模型没有下一候选、且在线自然发生了至少两次“终点后由新 workflow_id 从高概率起始角色开始”的交接后，尝试提前装载初始分布累计概率至少 0.85 的一至两个角色。会话交错、空闲超时、预测终点后当前实例继续等情况会重置交接证据。没有向前读取测试流；各实例原有后验仍独立，规则仅控制是否为未来实例试探性预取。最后一轮的预测也计入拷贝开销。[模型训练输入](../fig4/training/b2.jsonl) · [结束概率估计](train_boundaries.py) · [运行时判定](../../../../runtime/kvflow-hmm-branch-start/python/sglang/srt/hmm_shadow/workflow_starts.py) · [CPU 测试](cpu-tests.log)

未开启探针的计时顺序为原版、已有 HMM、新 HMM，并另作反序。带探针运行只用于原理诊断。报告保存逐位置输出比较和真实入队至可用的回载等待时间。

```bash
source environment/runtime.sh
work=experiments/active-hmm/paper-matched/branch-prefetch
python "$work/train_boundaries.py"
python "$work/run.py" --profile fig4-4096-32-b2 --order hmm --device 0 --candidate "$PWD/runtime/kvflow-hmm-branch-start" --role-model "$PWD/$work/b2-boundaries.model.json" --out "$PWD/$work/new-replay"
python "$work/report.py"
```

完整候选源码为 `b8e8513374a3cb1d11527940fb1758ac09f87729`。相对 `2a2850d56a879f2912fe66e0c749a15d5f49d7de` 的补丁同时包含可选只读探针和新策略。在现有 checkout 上可先以 `git apply --check path/to/workflow-start.patch` 校验。使用原两项 HMM 参数即可；不含 `metadata.workflow_end_probabilities` 的原有模型不启用跨实例预取。携带该字段时需要单 pipeline rank 和开启 prefix-lookahead；损坏概率表触发显式的加载错误。无角色、未识别角色、无实例及交错请求会抑制或重建交接证据。训练辅助脚本只读取同一份已归档训练轨迹，使结束概率与各隐状态一一对应。[源码补丁](workflow-start.patch) · [计时结果](RESULT.md)
