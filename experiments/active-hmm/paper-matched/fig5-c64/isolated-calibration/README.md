# 图 5 的独立校准、132 GB 冷启动实验

原图和 GPU-only 使用 1224da8。候选使用 c97fc50 的角色 HMM 缓存路径，开启前缀 lookahead，关闭 host lookahead，验证解码器保持关闭。之前 96 GB 系列的 HMM 是 22ab261；两个系列各自独立，不可把结果差异全部归因于主机预算。三个正式进程都从空 cache 开始，只让各角色按相同的冻结顺序分别预热两次固定模板，然后对 round 1 的 64 个工作流各回放十次完整输入，每次贪心输出 256 个 token。640 次用于训练 HMM 的原始 round 0 调用保存在先前的独立 GPU-only 服务；本组不将校准请求写入正式进程。训练日志与角色模型均以原锁文件 SHA 验证，正式留出、训练数据和模板次序不随本轮结果变化。[数据及模型 SHA](cpu-design.json) · [独立校准记录](../measured/frozen-model.json)

RTX 4090 单卡、Llama-3.1-8B BF16、Triton prefill、FlashInfer decode、256-token prefill、B16 decode CUDA graph、最多16个运行请求，设备 KV 32768 槽，原版与 HMM 的主机 KV 132 十进制 GB。64 个 HTTP 客户端共同开始，各自等待上一步完成后继续，独立推进、无阶段栅栏。原图端按客户端实际进度更新图，HMM 端接收当前 agent_id、实例 ID。运行顺序为原版、HMM、GPU-only。全部重新测量，每臂一个完整并发组，保留部分失败的原生证据及内核 memory.events 变化。[容量核算](../host-capacity.md)

完整带输出的唯一 KV 路径 982391 槽，主机逻辑池 1007080 槽。132 GB 的单张锁页张量会向上取至 128 GiB，原 96 GB 逻辑池实际也使用同样大的单张张量；实际可用主机槽随逻辑 GB 参数上升。设备驱逐候选和请求入场问题仍可能发生。

从项目根运行 CPU 核对和在已分配的空闲单卡时段运行三臂。GPU 采样与 cgroup 资源记录从每臂实际开始到结束，正式数据与先前 96 GB 记录单独保存。三臂的 CPU 测试强制使用既有冻结模型，并核对新进程只接到相同模板预热和 round 1。[CPU 测试输出](cpu-test.log)

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/fig5-c64/isolated-calibration
CUDA_VISIBLE_DEVICES='' python "$d/bench.py"
python -u "$d/bench.py" --run --device 0 --out "$d/runs"
```
