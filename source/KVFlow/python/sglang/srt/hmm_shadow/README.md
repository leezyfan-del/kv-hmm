# KVFlow 请求历史与 HMM 前缀预测

这个模块预测**同一工作流下一次成功文本生成请求在首次 Radix 匹配中命中的前缀**。设定 `--hmm-shadow-log` 开始采集，再指定 `--hmm-shadow-model` 即可逐请求输出后验与预测。客户端只需标出同一次工作流运行，预测器不读取 `/v1/update` 或工作流图。若原应用继续发送执行距离，KVFlow 仍用它选择驱逐与预取对象。

## 运行与复查

在这台复现机器上可以直接用已训练好的模型启动。试验目录每次新建，服务监听本机 18081 端口。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
demo=$(mktemp -d "$KVFLOW_ROOT/experiments/hmm-demo-XXXXXXXX")
trained="$KVFLOW_ROOT/experiments/hmm-shadow-20261208/selected-model.json"
bash scripts/serve.sh Meta-Llama-3.1-8B kvflow \
    --hmm-shadow-log "$demo/predictions.jsonl" --hmm-shadow-model "$trained"
```

另开终端运行同一组角色前缀的受控客户端。它会向真实服务发送普通 `/generate` 请求。将 `--instances` 改大即可增加独立实例。自己的应用也可以在每次请求的 JSON 中传入 `workflow_id`，例如同一任务的三个 Agent 都使用 `"workflow_id": "order-812-run-01"`。每次新的运行使用新的 ID。原生 `session_params.id` 可作为已打开 session 的回退标识。批量调用支持逐项传入实例 ID。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
python source/KVFlow/scripts/bench_hmm_workflow.py --cohort test \
    --instances 2 --concurrency 2 --instance-offset 60 \
    --output "$(mktemp -d)/client"
```

要训练自己的模型，用单独的 JSONL 启动采集服务，仅传 `--hmm-shadow-log`，运行训练工作流后再训练。以下命令可直接用已保存的训练轨迹和新留出轨迹复核实验，其中 `evaluate` 会独立重放 Forward 并核对日志中相同模型指纹的在线预测。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
runs="$KVFLOW_ROOT/experiments/hmm-shadow-20261208"
cli="$KVFLOW_ROOT/source/KVFlow/scripts/hmm_shadow.py"
python "$cli" train --log "$runs/train.jsonl" \
    --model "$(mktemp -d)/model.json" --states 5 --seed 0
python "$cli" evaluate --train-log "$runs/train.jsonl" \
    --test-log "$runs/fresh.jsonl" --model "$runs/selected-model.json"
```

## 从一次请求到一次预测

1. **关联实例。** TokenizerManager 传递请求到达时间。Scheduler 将显式 workflow ID 或原生 session 生命周期关联到请求。`agent_id` 是角色标识，`rid` 是单请求标识。匿名、报错、内部零生成预热、输入嵌入和多模态请求跳过采集。原型适用于单 DP 副本、prefill/decode 同部署。TP/PP 只在首个 rank 记录。
2. **保存首次真实匹配。** `Req.init_next_round_input` 和按前缀排队的调度路径已经访问 Radix 树。在第一次匹配时从 CPU 侧获取已命中的 token 范围、GPU/host 长度以及对应末端节点 ID。摘要使用 BLAKE2b-128，含模型路径、revision、LoRA ID 和完整命中 token 序列。第一次匹配后的分块 prefill、回载和重匹配不会覆盖这份快照。没有命中则记为 `<miss>`。
3. **请求完成后更新。** 最终输出处取得生成长度和停止原因，每个请求向有界队列提交一次。后台线程按实例更新状态并逐行写 JSONL。输出长度的分桶上界为 0、16、64、256 token；请求间隔的分桶上界为 0.1、1、10、60 秒，各有末档。间隔从上次完成算到本次到达，序列首步另设缺失档。此间隔同时受应用处理、网络往返和工具等待影响。
4. **离线拟合、在线过滤。** 每个隐状态对应四个离散发射分布，给定状态时假设各特征条件独立。Baum–Welch 在各条训练轨迹上分别做前向–后向估计并汇总计数，加平滑避免零概率。线上只用截至当前的观测，先得到过滤后验，再乘状态转移矩阵和前缀发射矩阵得到下一步分布。状态编号由拟合决定。
5. **读取日志。** `posterior` 是按状态编号排列的概率。`next_prefixes` 保存最多五个具体摘要及其无条件概率。`miss_probability`、`unknown_probability` 和 `other_prefix_probability` 分别表示下次无命中、训练词表外和其余已知前缀的概率。`recorded_at` 是预测计算完成、准备写日志的时刻。`model_sha256` 标识模型文件。纯采集模式只产生观测。
6. **回查树节点。** 用预测摘要连接之后观测的 `prefix`，从该行读取 `matched_tokens`、`device_matched_tokens`、`host_matched_tokens` 和 `node_id`。`node_id` 是匹配时快照；新日志的 `server_run_id` 区分进程，早期实验每次启动单独一个文件。树可分裂或驱逐，摘要相同的节点在另一时刻可能已有新的 ID。模块只保留标量。未来用于实际搬运前还须重新核对驻留状态。

### 并发和数据边界

各工作流可交错。对同一实例同时发出的请求，完成顺序可能与到达顺序相反。线上按完成顺序过滤，检测到重叠便重开轨迹；离线额外按每个实例的完整起止时间检查，对出现内部重叠的实例全部排除并报告数量。这样短请求抢先完成时不会制造虚假的“下一次到达”训练标签。多个独立实例同时运行仍可用于训练和评估。若要评估单实例内的并行分支，需要分支标识或按事件集合定义预测目标。

每个进程最多保留 4096 个活跃实例的后验，最近最少使用的实例被移出后重新从初始分布开始。采集队列满时丢弃观测并记录计数，下一条成功入队的观测会触发所有实例断开轨迹。训练和评估都遵守 `sequence_id` 边界，且拒绝训练/测试共用实例或模型训练日志指纹不匹配。停止服务前应先等待最后一个请求的观测写入。输出文件以追加方式打开。

### 数据能回答什么

这个预测目标受到缓存策略影响。完全驱逐的前缀会留下 `<miss>`，服务无法仅凭这条匹配记录识别原本想复用哪段前缀。模型路径或动态 LoRA 注册标识变化也会影响跨运行的词表覆盖。用于另一种策略的反事实淘汰实验，需要另行记录与缓存驻留无关的请求前缀键，或用相同 token 输入做受控回放。

评估中的 Top-1 是下一步确有匹配时，排名首位的具体摘要精确命中的比例；未见过的实际摘要计为失败。NLL 使用全部可评分转移，以自然对数计量，未见摘要归入未知类别。训练、预测和打分均无跨实例转移。研究执行阶段时，可按同一个前缀及当前最大后验状态分组，对照各组实际后继计数。在角色提示、工具或负载改变后，须另做留出评估。
