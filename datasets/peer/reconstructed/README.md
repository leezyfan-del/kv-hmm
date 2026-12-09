# PEER 四阶段固定提示的本地重建

KVFlow 论文第 9 页 §4.2 描述了用 PEER 四阶段模板、每个 agent 采样的角色与指令，以及 LLM 生成的固定提示构造财务问答工作流。公开 PEER 数据随附 100 道金融问题及角色模板。论文未给出生成模型、抽样菜单、随机种子和最终逐条提示，因此本目录保存一套可复现的本地选择。[KVFlow 论文](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf) · [PEER 源版本](https://github.com/agentuniverse-ai/agentUniverse/tree/f3d87c7eec2adf10a799a815e76f18965224e54d)

每个实例依次包含规划、分析、撰稿、评审四个 agent。将公开 FinQA 说明里的九类金融问题译作专业方向，与四个阶段中文名组合为角色菜单。各阶段分别从公开 YAML 的 5、8、7、2 条列举指令中抽一条。随机种子 20250704 固定，128 个实例共 512 个模板、167 种不同的阶段/角色/指令组合。选择产物可以仅用 CPU 重建。[抽样记录](selection.jsonl) · [原文选项、源文件哈希和抽样规则](selection-manifest.json)

生成器使用本地 Qwen3-8B 的非思考聊天模板，BF16、PyTorch SDPA、温度 0.75、top-p 0.9、top-k 20、最多 224 个生成 token。每批 16 条，第零批种子 74052025，此后按批递增。模型收到该阶段公开的角色简介、阶段目标、采样的专业角色及指令。信息输入只来自四个模板和公开分类说明。FinQA 试题、答案、已有测试轨迹和 HMM 参数均未传给提示生成模型。

最终固定提示由短金融应用头、本角色公开阶段目标、实际生成的文字和固定问题标签组成。每条保留公共头与模型生成文本的边界，生成模型 token ID 与服务模型 token ID 分别记录。在不同 CUDA/Transformers 环境下，抽样或浮点运算可能改变输出，正式回放使用已冻结产物的 SHA。生成过程按整批持久化，重新执行可接续未完成的批次。

在项目根目录运行以下命令，GPU 调度需先分配相应物理设备。

```bash
environment/venv/bin/python datasets/peer/reconstructed/generate.py prepare
CUDA_VISIBLE_DEVICES=2 environment/venv/bin/python datasets/peer/reconstructed/generate.py generate --device 2
```

生成结果写入 `generated.jsonl`，每行含稳定的 `template_id`、`agent_id`、`instance`、`stage`、`role`、`fixed_prompt`、`fixed_prompt_sha256`、`generated_text`、采样与真实生成 token ID。实际测量与四通用模板的历史实验独立保存。[工作流回放](../../../experiments/active-hmm/paper-matched/fig7-reconstructed/README.md)
