# 图 6 的 PEER 负载核验，128 个并发实例

图 7 的自然 KVFlow 捕获覆盖 FinQA 全部 100 道公开题，其中前 28 题各分配两个独立实例。每个实例依次完成四个真实模型调用。512 个请求共输入 **188,045** 个 token，其中固定模板 **140,544** 个、动态后缀 **47,501** 个，模型实际输出 **31,189** 个。[逐请求拆分与按角色统计](lengths.json) · [原始捕获](../../fig7-128/runs/captured-inputs.jsonl)

| 长度（token/请求） | 最小 | 中位数 | 最大 | 均值 | 总数 |
|---|---:|---:|---:|---:|---:|
| 固定模板 | 207 | 273.5 | 344 | 274.50 | 140,544 |
| 动态后缀 | 9 | 113 | 167 | 92.78 | 47,501 |
| 完整输入 | 230 | 357.5 | 486 | 367.28 | 188,045 |
| 实际输出 | 2 | 64 | 64 | 60.92 | 31,189 |

固定部分从 BOS 计起，到模板中第一个随本题变化的字段为止。跨越字符边界的 token 计入动态后缀。使用与此前 72 条记录完全相同的 Llama tokenizer、原始偏移量和计算函数。规划、执行、表达、审查各有 128 个请求，固定长度分别为 344、207、335、212。482/512 个输出达到本地 64-token 上限。[拆分定义](../measure.py) · [原 72 条记录](../lengths.json)

![真实 512 个请求的固定模板、动态后缀、输出长度密度](lengths.png)

密度图复用原绘图程序的 10-token 分箱，每条直方图所围面积为 1。峰值表示更多请求的长度集中在该区间。密度不评价缓存或推理性能，也没有越高越好的方向。论文图 6 的逐请求长度样本、原 KDE 数值及带宽未知，本图使用真实本地捕获的经验密度。[论文图 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9) · [绘图程序](../plot.py)

按同一 RID 对照 SGLang GPU-only、原图 KVFlow 和无图 HMM 三个冻结臂，**512/512 条的提示文本、输入 token ID、固定长度与动态长度均相同**。因此三个冻结臂的输入长度分布和输入总数完全一致。三臂的实际输出总数分别为 31,202、31,294 和 31,173；图中输出采用自然捕获的 31,189 个 token。[冻结运行与输出核对](../../fig7-128/runs/comparison.json)

从项目根目录可以在 CPU 上复算。绘图命令使用安装了 Matplotlib 的 Python。

```bash
FIG=experiments/active-hmm/paper-matched/fig6
CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=false environment/venv/bin/python "$FIG/peer-128/measure_capture.py"
python "$FIG/plot.py" --input "$FIG/peer-128/lengths.json" --output "$FIG/peer-128/lengths.png"
```
