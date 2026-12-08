# PEER 原 BF16 跨批数值诊断

四个原 BF16 自然运行共 256 个响应。16 道 FinQA 题使用冻结的四阶段请求。每实例在上阶段响应后立即放行下一请求。另有 8 个 FP16 自然进程。原 BF16 受控探针另含 18 条条件记录，共 108 个条件内响应，其中波次 96 个、单发 12 个。每个 priming 长度下 16 请求波次重复两次才是 32 个响应。四个自然进程没有返回 logprob。[逐对审计](audit.json) · [原始受控探针](../bf16-probe/observations.json)

| 原 BF16 自然臂 | 实际 cached_tokens 同值的分歧/总数 | 实际 cached_tokens 异值的分歧/总数 |
|---|---:|---:|
| GPU-only / KVFlow | 1/36 | 6/28 |
| GPU-only / HMM | 1/38 | 8/26 |
| GPU-only / HiCache | 1/33 | 10/31 |
| KVFlow / HMM | 1/39 | 4/25 |
| KVFlow / HiCache | 2/23 | 11/41 |
| HMM / HiCache | 0/28 | 10/36 |

同缓存数仍分歧的三个不同请求均来自同一个 64 请求样本。016-reviewing 的 214/214 命中在第 34 个 token 出现 102924/107740。019-expressing 的 344/344 命中在第 2 个 token 出现 14196/74694。022-expressing 的 344/344 命中在第 4 个 token 出现 596/374。缓存长度为服务端报告的复用 token 总数，无法核实这段 KV 的数值历史是否逐位一致。[审计程序](audit.py)

| KVFlow / HMM 差异 | 首分歧下标，从 0 起 | KVFlow / HMM token | 实际缓存 | 另一受控运行中满足匹配的 top-2 间距（nat） |
|---|---:|---|---|---|
| 015-expressing | 2 | 1432 / 128001 | 344 / 353 | HMM 一侧 0.125 |
| 018-expressing | 2 | 19884 / 4077 | 345 / 353 | 无匹配 |
| 019-expressing | 1 | 14196 / 74694 | 344 / 353 | HMM 一侧 0.0625 |
| 020-planning | 38 | 304 / 323 | 347 / 0 | 仅表达角色做过探针 |
| 022-expressing | 3 | 596 / 374 | 344 / 344 | HMM 一侧 0 或 0.0625 |

表末列要求 RID、缓存数、该步之前全部 token 和该步胜出 token 一致。这样的探针上下文仍与自然运行有别，五条自然差异的双侧真实 margin 全部缺失。015 在单发 353 命中时选 1432 且与 EOS 平手，与 16 题同波次后转为 EOS，margin 0.125。自然 KVFlow 实际缓存 344，那个单发平手无法匹配它。[受控双重复证据](../bf16-probe/reproducible.json)

## 算子及可检验的假设

- 原 BF16 配置使用 Triton prefill 与 FlashInfer decode。安装的 FlashInfer 0.3.0 的 decode wrapper plan 没有 fixed_split_size 参数。KVFlow 的 Triton static 环境变量只控制 Triton decode，其自动分片依赖全批次长度和头数占用。用相同 Triton 后端、相同累加选项比较 auto 和单分片，才可单独测量分片。原 FlashInfer 与 Triton auto 可用于估计切换解码后端的整体差异。[原始配置](../../fig7/runs-8b/02-kvflow/server-config.json) · [Triton 选择分片](/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-ab-baseline/python/sglang/srt/layers/attention/triton_backend.py:148)
- 本版 Triton extend 分两轮遍历历史与新增 KV，缓存命中点改变两轮的分块边界。即使固定 decode 分片，来自 prefill 的历史 KV 仍可能带入误差。密集投影走 F.linear，词表投影走 torch.matmul，存成 BF16 后转 FP32，贪心用 argmax。共同缓存数与固定温度无法确定 GEMM、prefill、decode 中的唯一责任项。[extend 第一轮](/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-ab-baseline/python/sglang/srt/layers/attention/triton_ops/extend_attention.py:149) · [第二轮](/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-ab-baseline/python/sglang/srt/layers/attention/triton_ops/extend_attention.py:251) · [logits](/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-ab-baseline/python/sglang/srt/layers/logits_processor.py:458)
- KVFlow 论文按并发工作流完成时间评估 PEER。Thinking Machines 的原作者实验结合多种批不变算子，在另一套 vLLM/Qwen3-8B 测试中 1000 个生成结果全等，也实测了性能成本。SGLang 作者实现分开处理固定 GEMM 与 attention 的 KV 分片。本机尚无 BF16 单因素自然对照能证明只改一项即可解决全部 64 条。[KVFlow 图 7](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=7) · [Thinking Machines 原始实验](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/) · [SGLang 作者实验](https://lmsys.org/blog/2025-09-22-sglang-deterministic/)

## 独立诊断入口

vendor 目录只保留 Thinking Machines 原仓库的 1 个算子文件和 MIT 许可证。固定版本 f22b1fbe534b1fe045080f44a970a441caaf3c4f。本地 Triton 3.4.0 在 GPU 完全隐藏时把原 BF16 128×128×64 配置编译为 SM89 cubin，包含 BF16 Tensor Core 指令，离线样例共享内存 32768 字节。CPU 同时检查了两个冻结源码版本的替换位置及相同修改内容。GPU 正确性、速度、PEER token 全等仍需实测。[原作者源码](https://github.com/thinking-machines-lab/batch_invariant_ops/tree/f22b1fbe534b1fe045080f44a970a441caaf3c4f) · [CPU 编译结果](compile-sm89.json) · [双侧补丁一致性](patch-check.json)

从本目录执行下列 CPU 命令，PY 指向本工程 environment/venv/bin/python。

```bash
CUDA_VISIBLE_DEVICES="" "$PY" audit.py
CUDA_VISIBLE_DEVICES="" "$PY" stage.py
CUDA_VISIBLE_DEVICES="" "$PY" gemm.py compile --output compile-sm89.json
```

分配设备后可先在真实 Llama 第一层和词表权重上以固定的合成激活行扫描形状和行位置。然后独立工作树仅按原作者固定 kernel 替换 unquantized 投影与 logits，保留原 attention、采样与 BF16。以下 GPU 命令尚未运行。不同 attention 选项可与两种 GEMM 交叉。使用同一配置完成 ABBA 及全序列与停止原因核对。首个对照即可区分已有 FlashInfer 与固定 GEMM。个别算子被改变仍可能改变原 BF16 基准自身的生成序列。自然计时禁止开启额外逐 token top-k 采集。

```bash
CUDA_VISIBLE_DEVICES="$DEVICE" "$PY" gemm.py gpu --output gpu-gemm.json
"$PY" stage.py --stage
"$PY" natural.py --device "$DEVICE" --gemm aten --attention flashinfer
"$PY" natural.py --device "$DEVICE" --gemm fixed --attention flashinfer
"$PY" natural.py --device "$DEVICE" --gemm aten --attention triton-auto
"$PY" natural.py --device "$DEVICE" --gemm aten --attention triton-one
```
