# PEER 个性化 agent 的自然捕获与冻结输入回放

128 个真实工作流使用 100 道公开财务问题。前 28 道各再运行一次，拥有单独的实例和模板。每例四个 agent 各自有稳定的服务端 ID，后端收到的 agent 名称空间含 512 个成员。角色家族另存为 `role`。每例只有一道财务问题，分析阶段收到该例实际规划文本，撰稿阶段收到分析结果，评审阶段收到撰稿结果。客户端于同一屏障释放，各实例在自己的上游生成返回之后才提交下一条。[固定提示来源与生成](../../../../datasets/peer/reconstructed/README.md)

先在专用校准进程中，用不同的实例 ID 和单独的虚构问题集执行相同模板的四步调用。每步实际生成一个 token，校准结束后以该进程的成功完成记录训练 HMM，仅使用各实例内的 agent ID 顺序。校准问题与 100 道测试题不重合。训练开销在所报测试延迟之外。每个测量臂使用新服务与相同的一条通用启动请求。一个测试系列中的每个模板只被调用一次，因此冷启动可以观察到不同 agent 共享的应用头与阶段职责，而 HMM 见过模板标识不能视作对应 KV 已驻留。

自然捕获使用原图 KVFlow。捕获后逐实例重建整条提示，完整核对 token ID、上游文字与停止原因。冻结臂共同读取这一份不可变输入，各自执行真实生成。每个工作流仍须等待同一臂自己的上一步返回，实际不同输出不覆盖冻结的下一步输入。将 `natural-hmm` 作为单独模式时，由它自己的上游输出重新构建下游。生成失败会保存已返回的完整请求，保存在 `partial-returned.jsonl`，并在 `failure.json` 记录不完整状态。

Llama 配置为单 RTX 4090、BF16、32,768 个设备槽、分层策略 6 GB 十进制 host 池、128 个准入名额、每次最多 64 个输出 token。四个阶段各自的固定模板在同一配置及不同配置间均复用。原图更新用每个实例的实际进度，单一有序通道发送 512 个 agent 的距离，每个自然或冻结图臂至多 513 次同步 HTTP 更新。图更新时间单列。测量起点在初始图更新与共同屏障之前，组结束取最后一条真实生成响应。没有重叠调度；每臂一个测量组。输出等价比较同时检查每个 RID 的完整输入、完整输出 token 序列与原生停止原因。

从项目根目录运行。训练、自然捕获完成后，冻结臂可独立运行。

```bash
script=experiments/active-hmm/paper-matched/fig7-reconstructed/bench.py
env CUDA_VISIBLE_DEVICES='' TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=1 environment/venv/bin/python experiments/active-hmm/paper-matched/fig7-reconstructed/preflight.py
for mode in calibrate capture gpu kvflow hmm-delivery63 kvflow-delivery63; do
    OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false environment/venv/bin/python "$script" "$mode" --device 2 || break
done
environment/venv/bin/python "$script" report
```

预检使用真实的 Llama 和 Qwen 分词器、隔离的 CPU 模拟传输与临时模板，覆盖 128、16 两种实例数、自然依赖、并发屏障、图距离和对损坏冻结输入的拒绝。[CPU 预检](cpu-preflight.json)

外部 Qwen2.5-32B 三卡 PP 服务可为前 16 个实例设置 `--url`、`--model-dir`、`--lanes 16`、`--context` 和单独的 `--out`。各模型分别训练和自然捕获各自的转录。外部模式还支持 `--server-log` 以记录实际后端批峰值。Qwen16 仅角色 HMM 使用 `hmm-role`，无需开启验证式解码。汇总中的 `speed_over_gpu_only` 取 GPU-only 组时长除以本臂时长，`time_normalized_to_gpu` 为其倒数。只有同输入、同输出和同停止的配对才额外填入 `identical_work_speed_ratio`。
