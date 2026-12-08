# 三阶段 Qwen2.5‑32B 的目标模型验证式解码

独立快照从 6d1f5d5 派生，使用已有三阶段传输环。模型权重、BF16、层分配 21/22/21、每阶段 10,240 个设备 KV token、8 GB 十进制 host 配额、真实请求并发与微批上限 1 均遵循原有 PP3 回放。验证多行共享唯一正在运行的请求页表，仅扩大 FlashInfer decode 的 indptr 与末页长度缓冲。选择 reference 时，两状态滤波器随本请求已经接受的输出更新，草稿从自身已见上下文检索。[冻结版本](revision.txt) · [CPU 数据核验](cpu-input.json)

每个 rank 独立形成草稿，以微批、RID、序列长度、最近已接受 token、草稿和是否原位重试核对邻阶签名。每一虚拟行仅可看到对应位置及之前的 KV。三阶的物理 slot 编号可以不同。最后一阶的目标 logits 按因果顺序验证候选，top-2 之差小于 1 时舍弃该位置以及后续草稿。只有通过的前缀可以改变请求历史。首步置信度不足或某一阶段没有借到空闲位置时，所有 rank 在对应微批的原后处理位置释放草稿并用相同的单行目标输入重算。输出环复用现有张量传输。多行 BF16 计算与逐行的规约形状可能不同，固定 margin 仍需实测核对完整输出。

CPU 运行了原有单 GPU 4 项、PP 签名/传输 5 项及新增的三阶 4 项。新增覆盖物理单行、各阶段借位失败、全接受、拒绝、EOS、原位重试。真实 scheduler 环在三线程 FIFO 替代 NCCL 时，每阶段观察到的 forward 行数为 4 再 1。每阶只建立一次原始 decode slot，最终输出相同单 token。NCCL 与模型前向需要三张实卡验收。[三阶测试](pp-tests.log) · [单卡回归](original-verified-tests.log) · [PP 回归](original-pp-tests.log)

在已批准的全卡独占窗口，从本目录以项目 environment/venv/bin/python 作为 PY 执行。下列 pilot 使用 10 个真实请求、320 个输出位置。report.json 同时记录运行时实际多行、提交的额外 token 和逐项正确性。通过后再跑 100 请求的同期比较。完整报告另列历史 GPU-only 分母。

```bash
"$PY" run.py --cohort pilot --rounds 1 --arm verified --width 8 --gate reference
"$PY" report.py pilot
"$PY" run.py --cohort full --rounds 10 --arm kvflow verified --width 8 --gate reference
"$PY" report.py full
```

原版 KVFlow 的请求仍执行 /v1/update。候选使用 HMM 前缀缓存和请求内草稿。上述两臂的端到端差值包含两项变更，独立 control 臂可仅打开 HMM 前缀策略并关闭验证式解码。前后轮来自同一固定轨迹，不能作为独立随机重复。三个阶段按同一目标输出分配或释放 KV，跨阶段累计统计中的 extra_tokens 不应相加。

## 交付版的同配置复测

在与单卡实验错开的三卡时段，交付快照使用 adaptive、宽 63、PP3 实际准入 1。PP3 采用跨阶段一致的置信度检查和原位重试。当前实现的单卡临界 KV 后缀重算仅适用于单卡。三臂顺序为普通原图、原图加相同解码器、无图 HMM 加相同解码器。每臂十轮、100 个真实请求，共用 4096/32/32 单分支输入、模型权重、容量与预热设置。归档的 GPU-only 对照按同一 RID、提示哈希、停止原因、输出 token 逐项核对。完整输出有差异的配对只列时间和差异条数。

```bash
R=/root/autodl-tmp/KVFlow-NeurIPS2025
cd "$R/experiments/active-hmm/paper-matched/pp3-verified"
source "$R/environment/runtime.sh"
python run.py --cohort delivery63 --rounds 10 --arm kvflow graph-verified verified \
  --width 63 --gate adaptive --candidate-source "$R/runtime/kvflow-hmm-delivery" \
  --candidate-revision c97fc50b9fa01a24f488b80db6ca5bd957a4d84c
python report.py delivery63
```
