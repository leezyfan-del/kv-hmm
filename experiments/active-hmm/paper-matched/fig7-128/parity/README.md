# 128 个工作流的 BF16 首次分歧与固定 GEMM 干预

同一原图 KVFlow 的自然捕获与冻结重放使用 512 条完全相同的 token 输入，433 条输出和停止原因全等。261 条缓存命中数量相同的请求中有 32 条输出分歧。另 251 条的命中数量不同，其中 47 条输出分歧。冻结图与冻结 HMM 的相应数目为 32/276 和 42/236。缓存 token 数相同只说明逻辑命中长度相同。实际 KV 值的数值历史、同批其他请求、每次累计规约顺序仍可能不同。[RID、首个不同输出位置、候选 token、命中长度和角色](historical.json)

| 同输入请求首个输出 token 就不同 | 规划 | 执行 | 表达 | 审查 |
|---|---:|---:|---:|---:|
| 原图自然捕获 / 原图冻结重放 | 3 | 0 | 1 | 0 |
| 图 / HMM 同一冻结回放 | 2 | 1 | 0 | 0 |

peer128-104-planning 使用公开第 4 题，完整规划输入 355 个 token。原图捕获、原图冻结、HMM 冻结均实际命中 345 个。三次运行首个输出分别为 118899、1432 和 118899。该步由预填的最后一个位置产生，尚未进行 decode。原自然图与自然 HMM 的 195 条不同下游输入在本地渲染器中都能追溯到前一角色实际解码文本发生变化；执行、表达、审查分别为 55、68、72 条。原始 128 并发日志没有逐请求 logits 或实际每一次 decode 的 RID 批列表，因此词表名次差或 margin 未知。[原始工作流日志](../runs/comparison.json)

本地 Triton extend 分别遍历已经缓存和新增的 KV。固定 dense GEMM 仅改变 BF16 的矩阵乘与词表投影，不能固定两段预填之间的边界、缓存中历史 KV 的舍入或 FlashInfer 解码分片。Thinking Machines Lab 固定 kernel 的两个候选源均从原图/HMM 各自基线派生、运行相同算子字节。GPU 隐藏时已将原 BF16 128×128×64 tile 编译为 SM89 cubin。原作者的全系统结果涉及多类算子。[本地编译](../../peer-parity/bf16-cpu/compile-sm89.json) · [双侧冻结版本](../../peer-parity/bf16-cpu/staged.json) · [原作者实现](https://github.com/thinking-machines-lab/batch_invariant_ops/tree/f22b1fbe534b1fe045080f44a970a441caaf3c4f)

实验直接复用 128 实例回放的同一 SHA-256、原模型、原 BF16、128 请求窗口、32,768 设备 KV token 和 6 GB host 预算。在同一张已分配的 RTX 4090 上依次运行固定 GEMM（图、HMM）和原版 GEMM（HMM、图）。每组均 512 条真实请求，按 RID 核验输入、输出和停止原因。性能评估还应考虑 Triton 首次 JIT 和批调度变化。

两种图臂在正式计时结束后清空缓存，单独测 peer128-104-planning 的首步，分别预填其 344 或 345 个前缀 token，再发目标单请求，或与同一冻结数据的真实 peer128-001-executing 双请求一同发送。每种条件重复两次，记录目标实际命中、实际 prefill 批形状及生成 top-5 的 logprob。这是受控诊断，所得 margin 不能代填自然运行。若固定 GEMM 后同批或同命中数仍出现分歧，便可反驳“单独固定 GEMM 足够”的假设。

```bash
PY=environment/venv/bin/python
EXP=experiments/active-hmm/paper-matched/fig7-128/parity
CUDA_VISIBLE_DEVICES="" "$PY" "$EXP/audit.py"
TOKENIZERS_PARALLELISM=false "$PY" "$EXP/run_intervention.py" --device "$DEVICE"
```
