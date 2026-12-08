# Qwen2.5-32B 三阶段流水并行验证

三张本机 RTX 4090 24 GB 各持有 21、22、21 个 Qwen 层。此路径限于图 4 的单条请求串行到达、单节点、TP=DP=1、独立运行时，候选源提交 `decd80eff2ae2fbc674b03612174c0abd60fa698`，从已经修复悬挂 host 节点引用和已验证模板边界的 `22ab2619` 派生。带图原版和 GPU-only 的代码均固定到本机 Qwen PP 复现提交 `1224da8e`。各臂的原始源码、实际命令、GPU/CPU 缓存限额和逐请求 token 存放于运行目录。

| 环节 | 静态核查和保护 |
| --- | --- |
| 请求与身份 | 原有 PP 管线从 rank 0 开始，依序转发同一批已编码请求，包括 `agent_id`、`workflow_id`、完整 token IDs 和图控制消息。各 rank 各自收集相同角色序列，rank 0 在输入上加上同一单调时钟时间，排除空闲到期在不同 GPU 上跨越阈值的分歧。使用 Session API 时，以创建后首个请求的共享 rid 识别本次会话。 |
| 小批次与收发 | 三个 scheduler 独立执行 `get_next_batch_to_run()`。禁用本地计时合批、接收跳步、投机解码、混合分块等不适用设置；本实验显式限制运行中请求数和微批大小为 1。复用原有相邻阶段的请求通道携带微批签名。下游在进入 hidden-state 收发前检查空微批、模式、rid、逻辑 prefix 与本次扩展长度、序列位置、输出及相关保留/预取决定。分歧会触发 scheduler 失败并给服务父进程发 SIGQUIT。 |
| GPU/host KV | 每阶段引擎只分配本地层。host pool 从本地 GPU pool 读取 head、层数、dtype，以本地页索引拷贝。HMM 在最终 prefill chunk 完成后调用当地 radix tree 的 `load_back`，仅在当前被预测角色的缓存节点仍连接到树且有有效 host 备份时尝试。三个阶段的物理页号和 host 容量按层数换算出的 token 数可以不同。 |
| Holding 与 admission | 实际选中的分支已包含在上游请求，HMM 没有在每层再抽样。每个阶段用相同角色历史、到期时刻和输入 token 计算角色距离/模板，更新本地 AgentManager 的优先级。不同的 CPU/GPU 拷贝完成时间仍可能改变可淘汰集合或匹配的一段 token。已有 PP 对正在回载的请求在本微批内轮询；初次可用空间不足且存在待完成拷贝时等待再试。候选增加与 watchdog 同宽的等待期限及上述布局检查。 |
| Shadow 与范围 | Shadow 仅 rank 0 写入。验证关闭扩展 host 优先级、bulk kernel、外部存储和 batch wait。每次实测以同组原版输出为对照，检查全部输出 token 和结束原因。正常退出及布局一致仅说明对应工作负载通过；未给高并发图 5/7 或其他 PP 拓扑授权。 |

源码入口为 [PP 调度器](../../../../runtime/kvflow-hmm-pp3/python/sglang/srt/managers/scheduler.py)、[布局保护](../../../../runtime/kvflow-hmm-pp3/python/sglang/srt/hmm_shadow/pipeline.py)、[预测与本地树回载](../../../../runtime/kvflow-hmm-pp3/python/sglang/srt/hmm_shadow/cache_policy.py) 和 [host pool 分配](../../../../runtime/kvflow-hmm-pp3/python/sglang/srt/mem_cache/memory_pool_host.py)。31 项 CPU 测试包含微批不匹配时的拒绝、角色/布局/空批签名和跨 rank 使用相同输入时钟的推断一致性，实测三卡的结果单独记录。[CPU 测试输出](cpu-tests.log)

另用两个 4096/32/32 单、双分支本地文件做逐输入 CPU 对照。三个独立策略对象对两个 100 请求序列的角色优先级、保留长度和下一角色候选逐项一致，每组产生 90 次有目标的预取意向。此处没有启动拷贝。[同轨迹 CPU 核查](cpu-input-check.json)

从项目根目录运行如下命令，先进行一整轮十阶段验证。本地数据文件标记为图 4 单分支的 4096/32/32 规格。首次请求每阶段 12,288 GPU token 时，原版实际分配到 12,245、11,688、12,245，预算检查在预热前中止。此后各臂统一改用每阶段 10,240 GPU token，分层缓存臂每阶段 8 GB 十进制 host 容量。[首次分配记录](pilot/kvflow/pool-sizes.json)通过后可以在一个新的输出目录计时十轮，共 100 请求、3200 个生成 token，同配置 GPU-only SGLang 用作论文柱图的分母。此处只计一个十轮系列时，不能据此得到跨十系列的标准差。

```bash
source environment/runtime.sh
python experiments/active-hmm/paper-matched/pp3/run_pp.py --cohort pilot-10240 --tokens 10240 --rounds 1 --arm kvflow hmm
python experiments/active-hmm/paper-matched/pp3/run_pp.py --cohort series-10240 --tokens 10240 --rounds 10 --arm hmm kvflow gpu
```
