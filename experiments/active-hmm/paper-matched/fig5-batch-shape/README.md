# 图 5 并发形状对照

本次同期原版与无图 HMM 的全部 20480 个输出位置完全一致，平均四路整组耗时为 47.486 与 47.181 秒，观测比值 1.0065×。同源码有图控制的 80 个请求中有 1 个不同序列，详细限定见正式测量。[两轮三臂结果](three-arm/RESULT.md) · [首个分歧](three-arm/first-differences.json)

此前的四路独立工作流回放在 80 个留出请求中，有图 KVFlow 与无图 HMM 的输入、结束原因和逐个请求的 1024 个命中 token 全部相同，14 个输出序列不同。第一次分歧落在第 1、2、3、4、5 个生成 token 的请求数分别为 4、2、4、3、1。四个首 token 在 prefill 已经产生。历史进程日志中，有图版 prefill 可合并 1–4 条请求，HMM 可合并 1–3 条；采样的有图 decode 批出现 1、3、4，HMM 出现 1、4。接口的命中数将设备命中及主机回载合并。这些记录没有按每个 rid 还原 GPU KV 内容或每一步计算形状，因此不能锁定 14 次差异的唯一原因。[历史原始对照](../fig5/comparison.json) · [逐请求数据与历史批形状审计](cpu-check.json)

本实验复用图 5 同一份 1024/256/256 文件的第 0–3 号独立工作流。每一臂保存四条工作流真正并发的第 0 轮校准、以及每次完整十阶段的留出轮。沿用原先 HTTP 负载及图更新逻辑。四个客户端只在每轮启动时同步，收到本工作流上一个请求结果后即可独立开始下一步。没有阶段间栅栏。冻结模型只使用已有的第 0 轮校准轨迹。全四 lane、两轮为 80 请求/20480 个输出 token，是原论文 64 路负载的本机四路子集。[原始数据与计时口径](../fig5/README.md)

两臂共用同一份调度器代码、同一批量策略和 GPU 预算。首先将每批 prefill 限到 256 个新 token。全体历史命中 1024 token 后，剩余后缀恰好占满一次普通 prefill，预期各自以相同的单请求 256-token 形状运行。其次在原生 SGLang CUDA graph 只捕获 batch size 4，保持 padding 开启；1、2、3 或 4 条实际 decode 请求均使用同一个物理 B4 形状。流水线上可有四条真正运行的请求；同一张图减少不同 batch width 时的 kernel 选择差异，也可能减少启动开销。Prefill 拆小及 decode padding 自身也可能降低速度，需以实测为准。原版硬件调度的 graph-enabled 对照与 HMM 均使用这一设置。

- `graph-b4` 和 `hmm-b4` 使用完全相同的冻结源码 `22ab2619`，分别启用上游图逻辑和无图角色 HMM。前者关闭角色 HMM，后者沿用既有的角色模型与前缀预取。两条实际启动命令除此之外相同。
- `kvflow-b4` 使用原始 `1224da8e` 运行同一调度协议，可检验关闭 HMM 后与原版的等价性。`graph-eager` 与 `hmm-eager` 两个受控臂同用单请求 256-token prefill，关闭 CUDA graph，分解图捕获对一次异步并发运行的作用。
- 同一 GPU、BF16、同一 12,288 token 设备池和 12 GB 主机缓存、8 个允许入场请求、Triton prefill、FlashInfer decode、相同温度与 256 输出。没有增加 GPU 槽或用串行调度替代并发。测量采用每轮共同开始后的最后完成时间所在整批的墙钟，含真实 graph HTTP，每请求存全部 256 个输出 ID。

## 复现

在仓库根目录激活环境后执行。前两条只用 CPU。最后一条是在 GPU0 明确获准独占后才能开始的完整同调度器及原版控制，三臂用全两轮预计约 8–11 分钟。只做一轮快速互验可选 `--rounds 1 --arms graph-b4 hmm-b4`，两个新进程含预热及一轮校准、各 40 条计时请求，根据历史单轮 48–57 秒估计约 4–5 分钟。预估不作为性能结果。

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/fig5-batch-shape
python "$d/run.py" --cpu-check
python "$d/test_cpu.py"
python "$d/run.py" --device 0 --arms kvflow-b4 graph-b4 hmm-b4 --rounds 2 --out "$d/three-arm"
```

每臂另起干净服务、预热 40 个固定前缀各两次、校准一整轮。按留出轮实际日志区间检查 40 次 prefill 是否都报告 `#new-seq=1,#new-token=256,#cached-token=1024`，GPU 是否真实出现 4 序列 decode、是否捕获 B4 以及是否在 decode 中使用 CUDA graph。保留峰值在途数、每轮时间、所有请求输出及其输入哈希，逐位置交叉核对。报告还给出与旧自由形状同策略结果的输出一致数。如果原形状不同或未完全等输出，保留原始数据，耗时比只作描述。单个观测到的宽度和 wall clock 不单独证明收益来自 HMM。[实验和校验脚本](run.py) · [过慢客户端不阻塞其余工作流的 CPU 回归](test_cpu.py) · [CPU 结果](cpu-test.log)

同步阶段控制的脚本仅作后续诊断准备。在新目录中运行 `python "$d/waves.py" --device 0 --out "$d/wave-replay"`。它将每阶段四个真实请求按固定 lane 次序通过原生批量接口送入 scheduler；每个请求沿用独立的 agent、rid 和 workflow_id。原生 `SGLANG_ENABLE_COLOCATED_BATCH_GEN` 将该组请求一起交给 scheduler。四条工作流须在每个阶段结束时互等，这会改变论文自由推进的工作负载。该脚本没有进行本次 GPU 测量。
