# HMM 主动缓存管理

主动模式使用独立工作流的历史 Agent 访问来决定保留和预取。模型在请求到达时就能动作。它的观测是调用方已有的 `agent_id` 和实例 ID，因此即使这一角色的 KV 已完全驱逐，访问仍会进入预测历史。旁路预测的四特征模型使用请求完成信息，两个模型的 JSON 格式和决策时机不同。

## 在复现机器上运行

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
exp="$KVFLOW_ROOT/experiments/active-hmm"
model="$exp/active-agent.json"
CUDA_VISIBLE_DEVICES=0 bash scripts/serve.sh Meta-Llama-3.1-8B kvflow \
    --hmm-cache-model "$model" --hmm-cache-prefix-lookahead
```

调用 `/generate` 时传 `agent_id` 和唯一的 `workflow_id`。已有 SGLang session 可以提供实例身份。跨应用共用服务时，角色和工作流 ID 应带应用命名空间，以使训练与推理使用相同的角色字典。系统最多保留 256 个活跃实例的后验，默认在实例空闲 60 秒后丢弃。工具调用较慢时可用 `--hmm-cache-idle-seconds` 调整该时间。一个独立客户端进程可用以下命令调用，默认本机端口为 18081。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
python scripts/bench_active_hmm.py --url http://127.0.0.1:18081 \
    --profile branch --instances 2 --cohort demo --no-graph \
    --out "$(mktemp -d)/client"
```

上方模型对应 20 个角色的分支工作流。换应用时，先用 `--hmm-shadow-log <train.jsonl>` 运行独立训练实例，再拟合角色模型。缺少 Agent ID 的行会切断训练序列。训练日志只需来自训练侧，目标调用的未来轨迹不参与学习。

```bash
cd /root/autodl-tmp/KVFlow-NeurIPS2025
source environment/runtime.sh
python source/KVFlow/scripts/train_agent_policy.py \
    --log experiments/active-hmm/train/train.jsonl \
    --model "$(mktemp -d)/agent-model.json" --clones 2 --iterations 20
```

将 `--clones` 设为 1，即得到与主动系统使用同一发射字典、预取和保留逻辑的一阶对照。客户端仍可独立发送原 KVFlow 的 `/v1/update`。二者同时启用时，图给出的更早截止距离优先，下一步若有多个候选且模型置信度足够，则收窄图的预取集合。原更新接口未携带 workflow ID，因此图更新本身依据公布的当前角色估计分支概率，带实例的生成请求到达后再使用实例后验。

## 并发预填充

启动参数 `--hmm-cache-batch-wait-ms 20` 可让空闲的单 GPU 调度器合并真实到达的活动 HMM 工作流请求。默认值为 0。只有一个带实例标识的请求时，额外收集窗口最长为 3 ms。多个请求在队时，调度器启动它们需要的主机到显卡回载，使用最老请求的入队时间计算绝对截止时间。已有 decode 或 chunked prefill 时直接执行原调度。此开关影响 batch 形状，BF16 贪心生成在接近并列的 token 上可能发生变化。

## 决策过程

1. **阶段推断。** 每个角色可以从多个隐状态确定性发射。离线 Baum–Welch 估计初始和转移概率，在线只在当前角色的隐状态内更新过滤后验。对某个目标角色，从转移矩阵预计算今后各步里“至少访问过一次”的累计概率。它第一次达到阈值的步数就是此角色预测的复用距离。置信阈值由 `--hmm-cache-confidence` 控制，默认 0.6。多个近期活跃实例的本地距离取最小值。状态在进程内按实例隔离，空闲超时和容量上限控制历史长度。[模型实现](agent_policy.py)
2. **保留与驱逐。** 将距离映射到 KVFlow 的 AgentManager，并递增优先级版本。实际释放仍通过原缓存分配器及 Radix 锁。对于已从同一角色的实际 token 输入验证过的重复前缀，允许仅将可复用部分加入共享树。当前请求的私有后缀始终保留到生成完成或回退，之前已经被树拥有的节点保持引用计数。默认策略对置信预测采取这项优化。`--hmm-cache-keep-tails` 可单独关闭截断。[主动策略](cache_policy.py)
3. **提前回载。** 普通模式在 prefill 完成后选择概率最大的后继角色；只为确有 host 备份的可达节点排队。启用 `--hmm-cache-prefix-lookahead` 后，从角色级历史学习 token 模板，使用只读树遍历定位实际边界。对于两个角色合计概率高的歧义分支，可在剩余容量或已驻留的共享部分允许时再取第二个候选。此模式依据模板稳定性决定私有后缀的保留，无需下一角色身份也已确定。模板最多检查前 8192 个 token。无实例 ID 的预热可提供角色模板，但不进入任何工作流的后验。
4. **观测。** `/get_server_info` 的内部状态记录中含 `hmm_cache_stats`，可对比请求数、置信决策、实际预取提交、提交 token 数及限定共享范围的请求数。预取 token 是提交量，客户端报告的 cached tokens 则可包含主机回载。对两端同时启用 `--hicache-wait-metrics` 可记录请求因主机 KV 未就绪而等待的次数和累计纳秒。实际 PCIe 带宽需要硬件计数器。

主动后端使用单副本、KV-only 分层缓存及同机 prefill/decode。单卡模式支持并发的不同工作流实例。前缀截断要求 page size 1。同实例多分支同时发起调用时，模型按 scheduler 收到的顺序更新。可选 `--hicache-bulk-load` 对短、离散索引段使用跨层传输，也可以独立用于无 HMM 的单卡分层缓存服务。

Qwen2.5-32B BF16 另有单机三阶段流水线模式，适用于图 4 的串行请求。三个阶段共享到达时钟，按逻辑 token 位置、请求身份和预取决策核对微批布局，各自搬运本地层。该模式要求 PP=3、TP=DP=1、每个微批一个请求、运行请求上限 1、关闭 overlap 调度、page size 1 及 write-through。并发合批窗口、主机侧预测驱逐和跨层 bulk 开关在该模式下关闭。项目根目录下的 `experiments/active-hmm/paper-matched/pp3/run_pp.py` 可复现实验启动参数。完整十轮中两种策略的 3200 个输出 token 一致。

当微批的连续 decode 只改变 token 及其位置时，利用已有消息头编码这一变化，下游恢复全部布局字段再验证。其他微批传送完整布局。该路径的反向顺序对照入口是项目根目录下的 `experiments/active-hmm/paper-matched/pp3-compact/run_pp.py`。十轮中一个调度器命中紧凑路径 3000 次，原 KVFlow 和 HMM 分别用时 249.818 秒和 250.201 秒。

在项目根目录下可用下列命令启动三卡服务。此模型对应十个顺序角色、4096 个固定前缀 token 的实验。

```bash
source environment/runtime.sh
policy=experiments/active-hmm/paper-matched/fig4/training/b1.model.json
CUDA_VISIBLE_DEVICES=0,1,2 KVFLOW_CONTEXT=4192 KVFLOW_TOKENS=10240 KVFLOW_HOST_GIB=8 \
  bash scripts/serve.sh Qwen2.5-32B kvflow --max-running-requests 1 \
    --max-micro-batch-size 1 --page-size 1 --hmm-cache-model "$policy" \
    --hmm-cache-prefix-lookahead
```

自然语言输入常在问题或上游回答附近多复用几个 token。当前版本仅在连续三次观察到相同公共前缀边界，或观察到重复完整的独立角色提示后，才截断新请求的私有尾部。边界一旦改变就重新累计证据。这样一套策略可以同时服务预热过的角色模板和首次出现的文本工作流。

同时指定 `--hmm-shadow-log <文件.jsonl>` 可在完成事件的 `active_prediction` 内读取该请求入队时的过滤结果。每行保留当前角色内的 `clone_posterior`、完整下一角色分布和合并后的复用距离。前两个角色如有已知模板，还记录其哈希、模板长度和当时实际可达的树节点及匹配长度，方便与后续请求的首次命中关联。概率对应下一角色，多个角色可能共用模板。进程内的节点编号只适用于本次服务，模板哈希与旁路匹配使用相同的模型命名空间。

主机容量吃紧时，可以同时打开 `--hmm-cache-prefix-lookahead --hmm-cache-host-lookahead`。每次确实需要释放 host KV 页时，后者才把可达模板及其祖先映射到预测的复用距离。优先回收预测窗口内未命中、或更迟才会用到的叶节点，同分按原生 LRU 处理，仍受进行中的传输和树的父子依赖约束。该开关默认关闭。

## 预测串行工作流的交接

提供已知**完整结束**的独立训练工作流时，训练命令可增加 `--complete-workflows train-complete.jsonl`。每行保存 `{"roles":["planning","executing","reviewing"]}` 形式的完整角色序列。训练器按照每次观测的过滤后验估计各隐状态的结束概率，并在模型元数据中记录输入文件哈希。被截断的日志和单个请求的 EOS 都不能用作工作流结束标签。

单卡开启 `--hmm-cache-prefix-lookahead` 后，具有结束概率的模型会记录近期的实例交接。连续观察到两次终点后紧跟另一实例起点，才在下次高置信度终点按初始角色分布预取公共前缀。实例交错、长时间空闲或推定终点后继续循环会清除交接证据。每个实例的角色后验仍独立保存。缺少结束概率的模型继续执行已有的实例内预测。双分支实测的首次 GPU 命中与传输代价见项目根目录的 `experiments/active-hmm/paper-matched/branch-prefetch/RESULT.md`。

## 单卡目标模型验证式解码

对于非流式贪心文本请求，可用 `--verified-repeat-tokens 31 --verified-repeat-gate reference` 启用额外解码路径。该模式需要关闭 overlap 调度，使用 FlashInfer decode 和 page size 1。实验验证了单卡 BF16 Llama-3.1-8B。多请求同时在一个批次、采样、约束生成或流式输出继续经普通解码处理。应用通过原有生成接口发送请求。

`reference` 在本次请求的提示及已生成 token 中查找可续写的片段。独立的两状态 HMM 根据之前候选是否匹配实际输出更新概率，只在高置信度下提议。模型用同一请求页表的多个因果位置并行检查候选，遇到不符或低置信度就缩短提交长度并释放相应 KV 槽。另有 `hmm` 模式仅查找已经重复的短周期，`period` 模式可独立检验省略解码阶段 HMM 门控的影响。三者都可以配合原图或角色 HMM 缓存策略使用。

`--verified-repeat-gate adaptive` 使用同一组参数处理周期输出和自然文本。它对背景状态和 1–8 个 token 的周期状态进行前向滤波，合并给出相同候选的状态概率。在概率达到 0.55 时使用该周期草稿，其余情况使用当前请求的两状态引用预测器。每条请求独立建模，只使用当时已提交的 token 及自己的提示。角色 HMM 继续独立选择缓存前缀。服务计数 `lag_proposals` 和 `reference_proposals` 对应两种来源的提议次数，`extra_tokens` 是通过目标模型验证后实际额外提交的 token 数。

多行 BF16 计算可能留下与普通单行生成略有不同的 KV。当前单卡实现默认在后续出现接近的单行 greedy 分数时，用普通单行内核重建本请求推测过的私有后缀。仍需对新负载验证输出。设置 `--no-verified-repeat-refresh` 可复现关闭重建的消融。参数、停止条件、逐案校验和目标模型前向次数见项目根目录的 `experiments/active-hmm/paper-matched/verified-decode/`。

## 三卡流水线的目标模型验证

本机三张 RTX 4090 用 BF16 运行 Qwen2.5-32B 时，每张卡承担一段模型。启用无图角色预测，再加 `--verified-repeat-tokens 8 --verified-repeat-gate reference` 可以复现图 4 形状的单分支实验。使用 `--pp-size 3 --max-running-requests 1 --max-micro-batch-size 1`、关闭 CUDA graph 和 overlap，分层 KV 缓存使用 page size 1，采用 FlashInfer decode。三阶分别占用本地空间，对同一请求的候选、位置和结果进行核对，由最后一阶验证并同步提交。三卡路径使用多行验证和低置信度单行重试。单卡的私有 KV 临界重建仅在单 GPU 上可用。

省略 `--hmm-cache-model` 并照常发送应用图更新，可以在同一条验证式解码路径上测原图缓存策略。完整运行命令、训练文件、每阶段实际缓存预算和输出核对见项目根目录的 `experiments/active-hmm/paper-matched/pp3-verified/README.md`。默认 `--verified-repeat-tokens 0` 保留原有生成方式。

## 研究来源

多个隐状态可以发射同一个观测，这样相同角色的下一步分布仍能依赖历史。这里将这一结构用于 Agent 角色，并把过滤结果转为首次访问距离。[克隆隐状态模型原文](https://www.nature.com/articles/s41467-021-22559-5)

原 KVFlow 用 Agent Step Graph 和执行距离指导节点驱逐与预取。PBKV 的实验说明对多个未来步骤估计复用潜力、并保守使用预测，是有实证依据的参考。论文中的速度数据与本机的基线及指标应分别解读。[KVFlow 原论文](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b7971d31a7d5eb0f1eed2f8f6f368195-Abstract-Conference.html) · [PBKV 原文](https://arxiv.org/abs/2605.06472)
