# 串行工作流十倍加速所需的解码预算

本机 Figure 4 三组 8B/32 输出实验的原图 KVFlow 平均每轮用时为 6.48–6.97 秒。每轮有十个顺序请求，各生成 32 个 token。要把整轮缩短至十分之一，即使把图更新、排队、预填充、首 token 和 HTTP 收尾都记作零，后续 310 个 token 平均仍只能用 **2.09–2.25 毫秒/步**。这是一条达成目标的必要条件，用已完成的轮次和输出长度直接计算。现有 Figure 4 记录保存了每次非流式生成的总时长，无法恢复该请求的精确首 token 时刻。[逐轮预算与来源](budget.json)

已完成的 8 GB 压力实验提供了独立的流式观测。两次图基线的阶段总时长分别为 55.81 和 55.51 秒；分别有 43.88 和 43.87 秒位于首 token 到 HTTP 流关闭之间。这段时间包含生成后续 2480 个 token 和客户端收尾。HMM 两轮对应 44.30 和 44.76 秒。PEER 的另一组基线保留了每个 token 的独立 SSE 事件，在两个数据组上的首末 token 间隔除以后续 token 数为 17.03–17.43 毫秒/步。这些数字分别属于各自的模型输入与压力条件，不能直接代替 Figure 4 的 token 时间。[8 GB 逐请求结果](../../../threshold-8gb/repaired/result.json) · [PEER 测量](../../../peer/keep-tails/analysis.json)

## 在原始 Figure 4 请求上测到的时间

同一张 RTX 4090 依次运行原图 KVFlow 和 HMM。对 8192/32/32 单分支文件前两轮，每臂 20 个串行请求、640 个输出 token。所有 40 个请求都逐 token 产生可单独计时的 SSE 帧。两臂 20/20 完整序列逐 token 相同，各臂与对应的历史非流式输出也均为 20/20 相同。[逐阶段时间、逐 token 输出和校验](stream-results/comparison.json)

| 计时项 | 原图 KVFlow | HMM |
| --- | ---: | ---: |
| 第一、第二个完整工作流，秒 | 7.353，6.666 | 7.020，6.937 |
| 两轮总时长，秒 | 14.018 | 13.957 |
| 20 个请求的首 token 延迟之和，秒 | 2.611 | 2.099 |
| 首 token 到末 token 间隔之和，秒 | 11.308 | 11.829 |
| 620 个后续 token 的平均到达间隔，毫秒 | 18.238 | 19.078 |
| 末 token 到 HTTP 流关闭之和，秒 | 0.0048 | 0.0070 |

原图的两轮总时长包含 0.077 秒图更新，以及 HTTP 计时外的循环和本地记录等开销。HMM 的首 token 延迟之和少了 0.512 秒，首末 token 间隔之和多了 0.521 秒；实际两轮总时比为 **1.004×**。在两个顺序运行的短试验中，时钟、主机及采集开销也可能变化，现有证据不能将这 0.521 秒归因于 HMM。

原图约 **80.66%** 的两轮时间位于首 token 与末 token 之间。**如果这一实测区间维持 11.308 秒，即使其余耗时全部消除，加速也至多为 14.018/11.308 = 1.240×**。十倍则要求整轮总计不超过 1.402 秒。这条结论限定于本次串行模型、此输出长度及该区间维持不变的假设。[原图逐 token 时钟](stream-results/fig4-8192-32-b1/01-kvflow/token-events.jsonl) · [HMM 逐 token 时钟](stream-results/fig4-8192-32-b1/02-hmm/token-events.jsonl)

## 为何预测更好的前缀仍需解码

此处模型按 BF16 执行，单 GPU，未启用推测解码。一个输出 token 被选择后，调度器才以它为输入准备下一次 decode，逐层执行 Q/K/V、输出投影及 MLP。缓存的前缀 KV 能减少重算或传输等待，未包含尚未生成 token 的隐藏状态。HMM 更新前缀保留及预取决策，单条序列逐步解码的计算图仍然相同。[调度器](../../../../../runtime/kvflow-hmm-confirmed/python/sglang/srt/managers/scheduler.py) · [Llama 前向](../../../../../runtime/kvflow-hmm-confirmed/python/sglang/srt/models/llama.py)

CPU 读取本机 safetensors 文件头，32 层的 224 个 BF16 稠密投影合计 **13,958,643,712 字节**，未计词嵌入、输出头、KV 或激活。可以以此建立一个有条件的显存带宽模型。假定每个后续 token 都执行一次常规完整稠密前向，单条序列之间不能分摊权重读取，没有有效权重压缩；再慷慨地给每步 1 GiB 的跨 token 片上复用，且免除其余开销。需从显存读取的投影为每步 12,884,901,888 字节。以参考 RTX 4090 的 1008 GB/s 峰值计算，投影读取约需 **12.78 毫秒/步**。与 2.09–2.25 毫秒的预算相比，十倍目标约需每秒 5.7–6.2 TB 的等价投影带宽。该估算的适用范围限定在上述执行方式、参考显存带宽和流量假设内；尚未使用性能计数器测量每个 decode kernel 的实际 DRAM 字节数。并发批处理、量化、推测解码以及更高起始缓存等待可改变计算。[NVIDIA Ada 架构白皮书，附录 A](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf#page=30) · [计算代码](budget.py)

## 原输入的流式复核设计

预先固定 Figure 4 的 8192/32/32、单分支原始文件及前两轮，原图、HMM 各执行 20 个完整请求。使用原始预热、贪心参数、24864 个 GPU KV 槽与相应原始实验相同的 host 容量。独立服务分别接收相同输入；在客户端记录每个 SSE 帧的单调时钟、该帧 token 数和流关闭时刻，再和非流式参考逐请求核对全部输出、停止原因和输入哈希。保留第一到最后一个 token 的观测时长，若传输帧合并多个 token，保留真实分组，只对逐 token 单独到达的请求计算相邻间隔。客户端观测的 token 延迟包含 GPU、调度、传输与反序列化的影响。该复核用于测量阶段组成；原始非流式对照承担整工作流的正式计时。[采集与核验脚本](stream_probe.py)

```bash
source environment/runtime.sh
python experiments/active-hmm/paper-matched/fig4/decode-study/budget.py
python experiments/active-hmm/paper-matched/fig4/decode-study/stream_probe.py \
  --device 2 --out experiments/active-hmm/paper-matched/fig4/decode-study/stream-results
```
