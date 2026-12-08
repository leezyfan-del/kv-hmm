# PEER 保留完整缓存尾部的对照

首次 PEER 实验中，第 11 题执行和第 13 题表达分别比图基线少匹配了 9 个 token。本次候选同时指定 `--hmm-cache-prefix-lookahead` 和 `--hmm-cache-keep-tails`。冻结提交 d258e33 保留根据模板和 HMM 预测的预取，并将 `self.trim` 置为假，允许 KVFlow 对请求尾部按原样插入、复用及驱逐。HMM 仍然只接收实例与 Agent 标识。原版提交 1224da8 每次生成前接收工作流距离图。

首先测试同一公开 FinQA 文件中未使用的第 15–20 题；随后复测原来第 9–14 题。两个组都按 A/B/B/A 顺序，使用同一个用第 1–8 题轨迹拟合的模型、相同生成参数和逐级传递的真实角色输出。design.json 在新组开始前记录两个组、顺序、数据、代码、模型以及采样定义。保持 GPU 默认时钟、电源状态，不固定频率。每个臂独立启停服务器，先作相同的单次无关短请求暖机。研究的是短 PEER 角色链的缓存与延迟；其他负载需要额外验证。

客户端保留每个 SSE 事件携带的 token 数及相对于发送时刻的接收时间。`mean_after_first_s` 为每个请求从首 token 到末 token 的时间除以相邻 token 间隔数；只有一个输出 token 的请求没有该指标。若多个 token 在同一事件中到达，则该事件内部的时间不能单独观测。图更新时间单独计入 `step_ttft`。每 250ms 读取 GPU2 的 NVML 计数器和 CPU PSI，diagnostics.json 仅统计第一个步骤到最后一个响应之间的样本。CPU PSI 按累计 stall 时间的窗口增量计算，宿主机和整个容器的负载都可能来自其他并发作业。

每个请求的输入、所有输出 ID/结束原因、事件时间与缓存计数位于各臂的 client/requests.jsonl。逐样本资源位于 telemetry.jsonl。各组 comparison.json 和汇总 analysis.json 给出成对核验结果。旧组通过 FinQA 行号与角色关联首次实验，比较实际 token 序列和逐条命中数。

```bash
source environment/runtime.sh
python experiments/active-hmm/peer/keep-tails/run.py
python experiments/active-hmm/peer/keep-tails/analyze.py
```
