# 复现自然并发与数值诊断

本目录复用原图 7 的 16 个闭环客户端、64 个冻结请求、训练集和权重文件。原 KVFlow 使用干净 checkout，HMM 使用冻结的 confirmed checkout。所有改动都在实验启动参数或客户端，模型执行代码没有修改。实际运行的参数、环境、服务日志、每个 RID 的输入哈希、生成 token 和停止原因存于各臂的运行目录。

下列命令从项目根运行，输出目录需要为空。这里的 FP16 是把 BF16 权重载入为 FP16，本实验的语义核验同时列出 FP16 两臂间和原 BF16 运行间的结果。FP16-static 使用 Triton 解码、1 个固定 KV 分片和 Triton FP32 归约开关。预热只取独立训练题 1–8 的已归档角色输入，按每个角色取最长公共 token 前缀，各追加一个独立尾 token。图与 HMM 两侧都使用非业务角色名发出同样的四次预热，计时窗口从预热后开始。

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/peer-parity
python "$d/run.py" --device 1 --profile fp16-static fp16-default
python "$d/run.py" --device 1 --profile fp16-static-warm
python "$d/probe.py"
python "$d/run.py" --device 1 --profile fp16-static-warm --start 3 --order hmm kvflow
python "$d/summarize.py"
```

BF16 探针只在洁净原 KVFlow 上运行。每一条件从已清空的缓存开始。单请求和某阶段 16 个已归档表达请求的同步批都是受控诊断，不计入自然并发结果。不同条件改变预热前缀长度或批组成，并记录短生成的前 6 个 token、top-5 logprob、实际缓存 token 数及服务日志中的批形状。首次测量与重复测量互相独立。[结论和对照表](report.md) · [原始 BF16 探针](bf16-probe/observations.json) · [原始自然负载](../fig7/manifest.json)
