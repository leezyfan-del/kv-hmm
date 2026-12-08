# PEER Financial QA 的工作负载分布

KVFlow 正式论文图 6 描述固定提示、动态输入和输出 token 的长度分布。此处使用已完成严格输出校验的三个本地留出组，包含 PEER 公开 Financial QA 第 9–26 题、四个角色、72 次实际生成。对照双方的完整提示、输入和输出 token、结束原因均一致。原题文件的 SHA-256 保存在结果中，覆盖的实例可以逐行核对。

固定长度定义为模板起点到第一个按本题变化的字段之前的完整 token 数，含 BOS。跨越该字符边界的 token 计入动态后缀。输出长度来自模型返回的实际 token。每个调用最多生成 64 个 token。这是本地重建任务的分布，不能用于推定原论文生成提示后的分布；原图的 128/16 并发也没有在这 72 次串行请求中复现。这些数据用于检验负载，不作为加速指标。[原文图 6](https://proceedings.neurips.cc/paper_files/paper/2025/file/b7971d31a7d5eb0f1eed2f8f6f368195-Paper-Conference.pdf#page=9) · [输入、口径与原始长度](lengths.json)

![实测的三类 token 长度分布](lengths.png)
