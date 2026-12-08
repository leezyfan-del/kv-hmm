# 图 5 的主机 KV 容量核算

从锁定的图 5 文件及已完成的 GPU-only、HMM 服务输出重建所有完整 token 序列。页大小为 1，原生 `cache_finished_req` 按 `(origin_input_ids + output_ids)[:-1]` 插入。对所有序列按 token 字典序排序，用相邻序列最长共同前缀精确去重。固定前缀、校准与留出的结果已按每个工作流的阶段及 HTTP 实际完成顺序分别保存。阶段列是在各独立工作流完成相同编号以前所有阶段时，对这些输入求逻辑并集；实际运行没有阶段同步。这是所有历次已完成路径同时保留的逻辑容量；树可以提前驱逐，临时块及重新计算生成的其他分支另占空间。[原生插入规则](../../../../runtime/kvflow-ab-baseline/python/sglang/srt/mem_cache/radix_cache.py#L271) · [逐阶段及完成顺序计数](host-capacity.json)

| 模板与数据范围 | 唯一 KV 位置 | 十进制 GB |
|---|---:|---:|
| 全部 640 个 1024-token 固定模板 | 655351 | 85.898166272 |
| 加入 round 0 的 640 个实际完整校准提示，每次输出 1 token | 819191 | 107.373002752 |
| 上一行加每个固定模板 2 次各 1 输出的独立预热 | 819191 | 107.373002752 |
| 含上述校准、预热与完整 round 1 留出输出 | 1146230 | 150.238658560 |
| 新冷进程仅有固定模板预热与完整 round 1 | 982391 | 128.763953152 |

旧协议 96 十进制 GB 原生只有 732421 个主机槽，全部校准完成时比逻辑并集少 86770 槽。校准的第 9 阶段累计需要 737272 槽；按实际回复完成顺序的高水位也已保留。原版第一次顺序预热时，只有 373/640 个模板达到允许的全部 1023 token 命中，另有 257 个为零，第二次预热 640/640 个达到 1023。原有图的写穿阈值为 1，分配主机备份失败时会调用 `evict_host` 再重试；当前 INFO 日志没有主机逐节点回收计数。容量证据表明正式开始前已无法保留全部校准数据，实测部分模板需重算；无法凭这些数据区分成功驱逐数、重试失败数或断定设备后续耗尽完全由主机驱逐引起。[写穿与驱逐](../../../../runtime/kvflow-ab-baseline/python/sglang/srt/mem_cache/hiradix_cache.py#L151) · [原始模板命中](measured/kvflow/warmup.jsonl)

当前后端用单张连续的锁页 CPU 张量容纳全部 KV。所装 PyTorch 的 CachingHostAllocator 会将每个锁页分配请求向上取至 2 的幂。96 GB 逻辑池对应 128 GiB 实际锁页块；150–160 GB 逻辑池对应 256 GiB（274877906944 字节），大于 `/sys/fs/cgroup/memory.max` 的 206158430208 字节（192 GiB）。单独增大旧协议的主机参数到 151 GB 仍无法安全运行。所需 150.238658560 GB 超出单次锁页 128 GiB 边界，137 十进制 GB 也容纳不下全部路径。[KV 张量创建](../../../../runtime/kvflow-ab-baseline/python/sglang/srt/mem_cache/memory_pool_host.py#L311) · [实际安装的锁页分配取整](../../../../environment/venv/lib/python3.12/site-packages/torch/include/ATen/core/CachingHostAllocator.h#L200)

将训练留在已经归档的独立进程后，新正式进程的 640 份留出请求各有唯一角色和提示，固定前缀以外只各增加 256 动态输入和 255 待缓存输出 token。即使 256 个生成 token 的值发生变化，每个请求只有一条最终路径，完整保留仍只需 982391 槽。132 GB 有 1007080 槽，比最终逻辑并集多 24689 槽（3.236036608 GB），单次锁页仍取整为 128 GiB。此设置可在 192 GiB cgroup 的其余 64 GiB 容纳引擎和临时数据时尝试。三臂需要各自从冷重测，各回放同一份 1280 次模板预热与 640 份正式请求。旧 96 GB 的实测不能充作此新协议的对照。[新协议与实机核验入口](isolated-calibration/README.md)

从工程根在 CPU 重新核算：

```bash
source environment/runtime.sh
CUDA_VISIBLE_DEVICES='' python experiments/active-hmm/paper-matched/fig5-c64/host_capacity.py
```
