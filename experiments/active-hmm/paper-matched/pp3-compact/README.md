# PP 连续解码的布局传输

代码在独立工作树 `runtime/kvflow-hmm-pp3-compact`，提交 `2a2850d56a879f2912fe66e0c749a15d5f49d7de`。原有 PP3 候选保存在 `decd80e`。每个 rank 的相邻阶段消息先发 64 位有符号长度，空请求原路径只发一个零，带有序列化布局的路径还要发一段单独的字节数据。三阶段有两条相邻阶段链路。

候选按原 PP 调度循环给每个微批槽各保存一份最近验证成功的逻辑布局，空槽重置。只在空请求、连续解码、新布局恰好可从之前布局完整恢复时，发送负整数 `-1-token_id` 代替长度头。接收端据此恢复最近 token ID，使同一 rid 的序列长度和输出位置各加一，然后执行原来的九字段相等验证。首个 decode、请求或角色变化、前缀变更以及无法恢复的布局发送完整包。此编码可逆，全路径没有使用摘要代替比较。

[保护与编码](../../../../runtime/kvflow-hmm-pp3-compact/python/sglang/srt/hmm_shadow/pipeline.py) · [请求传输](../../../../runtime/kvflow-hmm-pp3-compact/python/sglang/srt/utils.py) · [PP 调度器](../../../../runtime/kvflow-hmm-pp3-compact/python/sglang/srt/managers/scheduler.py)

CPU 测试逐一修改完整签名的每个字段并检查拒绝，覆盖零 token ID、64 位边界、跨请求/空批的回退、长度头正常语义。用 CPU 张量替代 GPU 张量执行原通信函数，观测紧凑包 1 次发送、1 次接收、0 次 pickle，完整包是 2 次发送、2 次接收、1 次 pickle。[33 项 CPU 测试](compact-cpu-tests.log)

微基准从先前的 100 个 Qwen 请求取出实际 rid 和 3200 个生成 token，每次请求的首 token 来自 prefill，所以共有 3100 个 decode。模拟单请求串行、空接收队列时，每条链路携带的 pickle 数据包从 3100 降至 100 个，两条链路共减少 6000 次数据包发送。CPU 计时只包括布局编码、pickle 往返、完整逻辑验证。真实 GPU 的加速比需要配对运行确定，已在候选计数器中加入实际负数头次数 `pp_compact_headers`。[微基准和单位](compact-microbench.json) · [复算代码](compact_microbench.py)

反序实测使用原来三个阶段每阶段 10,240 个 GPU token、8 GB host、max-running-requests=1 的 4096/32/32 单分支文件，先运行带图 KVFlow，再运行紧凑协议 HMM。

```bash
source environment/runtime.sh
python experiments/active-hmm/paper-matched/pp3-compact/run_pp.py --cohort reverse --rounds 10 --arm kvflow hmm
```
