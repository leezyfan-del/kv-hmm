# PEER 真实文本串行实验

这组实验重建了一个四步 PEER 调用链。问题来自公开 FinQA 文件一共 100 个原始英文问题。角色提示保留作者 YAML 中的 introduction、target 和 instruction，按原顺序渲染为中文。使用第 1–8 行训练，第 9–14 行独立测试，选择在运行前写入 design.json。每个问题对应单独的 workflow_id。

| 调用 | 模板输入 |
| --- | --- |
| planning | 原问题 |
| executing | 原问题，planning 在当前实验臂的实际输出作为背景 |
| expressing | 原问题，executing 的实际输出作为背景 |
| reviewing | 原问题，expressing 的实际输出作为待审阅的答案 |

本地数据没有与这些问题逐题对应的检索、工具回包、历史执行轨迹或评测标准答案。因此这里每个角色只调用一次，未外接检索、搜索子问题解析器或审阅重试。训练资料附带的示范回答不参与提示。日期占位符固定为数据版本 2024-07-04，对话历史为空。每臂分别调用模型并把实际上一阶段的文本传下去，任何后续输出都不会写入前面的请求。

推理使用本地 Meta-Llama-3.1-8B BF16、temperature 0、正常 EOS 终止和每步最多 64 个新增 token。模型收到完整分词输入，超过固定上下文预算会使实验失败。生成触及长度上限时，后续角色会收到这次实际生成的有限文本。本实验衡量服务行为；财务结论的准确性未被评估。

训练用无图原版服务器产生的已完成 HTTP 轨迹拟合四角色、每个角色两个隐状态的 agent-distance HMM。独立测试对照使用冻结的原版提交 1224da8 和模板预测策略提交 d258e33；每次重启服务，先执行一条与问题无关的单 token 暖机。原版每个前台请求前提交当前真实步骤的四角色剩余距离图，已结束的角色取距离 4；候选只使用 workflow_id、agent_id 和因果历史。两边的 KV 池与上下文均为 1536 token。每次运行目录包含实际启动命令、后端参数、请求和返回逐 token 记录。

在复现工作区根目录运行以下命令，可继续未开始的臂并重新分析现有结果。完整重跑需要新的空实验目录，以免覆盖原始记录。

```bash
source environment/runtime.sh
python experiments/active-hmm/peer/run.py
python experiments/active-hmm/peer/analyze.py
```

design.json 保存输入数据和模板哈希。peer-agent.json 保存训练请求日志哈希。每个 client/requests.jsonl 都有原问题、完整渲染提示、输入输出 token 和实际结束原因。heldout-analysis.json 逐请求核验不同比较臂的输入、输出和预算。若某一步出现生成分歧，后续提示会忠实保留上游差异。
