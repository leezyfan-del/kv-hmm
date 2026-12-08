# 图 5 的 64 个并发工作流

从锁定的本地 `fig5-llama-1024-c64.jsonl.gz` 读取全部 64 个独立工作流。每个工作流有十个阶段，每一步使用文件中的 1024 个固定 token 和 256 个动态 token。正式留出是文件的 round 1，640 个真实请求，贪心生成恰好 163840 个 token。原始论文在 H100 上运行，没有公开运行时实际抽取的 token 或图 5 的逐臂预热细则。本地使用同规格的重建文件及一张 RTX 4090。全体 640 个 agent ID 互异；静态前缀之间最长共同部分仅一个 token。[论文口径和数据来源](../SOURCES.md) · [输入 SHA、角色及模型规模检查](cpu-source-check.json)

三个配置使用同一 CUDA 设备、BF16 Meta-Llama-3.1-8B、上下文 2048、32768 个设备 KV token 槽、最多 16 条请求同时入场、256-token Triton prefill 与只捕获 B16 的 FlashInfer decode CUDA graph，重叠调度开启。16 个活跃请求各占满 1536 个 token 后，仍留 8192 个设备槽供前缀缓存使用。原 KVFlow 和 HMM 各分配 96 十进制 GB 主机 KV；32 层、8 KV 头、head dim 128、BF16 的每 token KV 为 131072 字节，全部 640×1024 固定前缀需要 85.90 GB。96 GB 理论可容纳 732421 个 token 槽。GPU-only 使用相同设备池和并发入场上限。实机对照记录服务配置、实际原生日志分配和 cgroup 内存。整机约 503.5 GiB，容器上限 192 GiB，各臂依次启停。[实际资源时间序列](measured/resources.jsonl)

**校准与预热**采用本机的共同约定。三臂各从冷服务开始，执行全部 64 路 round 0，每次送入其完整 1280 个输入 token，生成 1 token，共 640 请求。训练函数仅读取第一个 GPU-only 进程已经完成的这些请求，按实例和阶段拟合 640 种角色、每角色两个隐状态的 HMM。在首次发出任何 round 1 请求前，锁定训练日志和模型 SHA。其余臂沿用同一冻结模型。三臂随即按 GPU-only 校准请求的发出顺序为每个角色提交两次独立、无 workflow_id 的固定前缀单 token 预热。各臂校准后的等待时间、预热角色顺序与预热请求完全相同。校准、模型训练和预热均排除在整组计时外。第 0 与第 1 轮没有完整提示相同的请求。两轮共用同一角色和固定模板，验证范围是已见角色处理新请求。[冻结模型与预热次序](measured/frozen-model.json) · [训练与服务代码](run.py)

**64 路仅在每一轮开头一起放行**。以后每个客户端等待自己上一步返回后即可继续，无阶段间栅栏。原图臂依照上游 API 用一个互斥锁更新 64 个工作流的合并图距离，设定初始图、各自的 9 次阶段更新、各自结束，共 641 个真实 HTTP 图更新。HMM 臂只提交本步 agent_id 和独立工作流实例标识。各阶段按冻结文件取提示，上一阶段返回仅决定下一请求发出的时刻。全体 arm 的客户端到达次序受真实系统完成时刻影响，输入、角色、rid、每个工作流的局部十阶段顺序和停止条件逐条对齐。

主指标是共同放行前首次应用图更新到全部 64 路结束的整组墙钟；另报最后真实生成返回的时间、用户级十阶段延迟、GPU-only 归一化和 KVFlow 归一化。服务日志按计时段记录实际批大小、图捕获、排队峰值，客户端记录在途峰值。按请求核对每个输出 token，完整保留所有发生偏离的 rid。单次独立留出轮用于量化本机观测，不能给出跨轮统计置信区间。

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/fig5-c64
CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=2 python "$d/test_cpu.py"
python "$d/run.py" --run --device 0 --out "$d/replay"
```

CPU 回归覆盖 64 条不同工作流确实能同时在途、慢 lane 的第一步不阻塞快 lane 的第二步、原图的每次更新始终含全部 640 个不同角色。另用临时虚拟角色验证 1280 状态 HMM 与 78,643,200 字节的首次访问时间查表能在 CPU 完成，临时模型未进入实际测量。[CPU 结果](cpu-test.log)

第一次运行的原有图服务在首批留出请求分配设备 KV 槽时退出。原始控制器在该异常退出后，由同一 `run.measure('hmm', ...)` 入口独立启动当次 HMM 臂。每个已完成臂包含所有 640 例。最终汇总支持含中断服务的系列，其逐案配对限定为完整服务之间。[16 路入场的原始核验](measured/RESULT.md) · [原有图分配错误](measured/kvflow/failure.json)

另设本机恢复组，仅将运行请求上限和物理 CUDA 图批量一起改为 8，原图、HMM、GPU-only 共用该配置。64 个 HTTP 工作流照常独立运行。按最大单序列 1536 token 计算，设备剩余空间增至 20480 槽；设备总容量、主机缓存、模型、全文件和所有校准/预热均沿用前述规定。恢复组使用 16 入场实验先前冻结的独立校准模型和相同的 640 个角色预热顺序，各臂仍真实回放 640 个校准请求及 1280 个模板预热请求。先启动原版有图，成功后顺次启动 HMM 和 GPU-only。如原版未完成，保存原始日志及实际完成的请求。[恢复组的 CPU 配置检查](recovery8-cpu.json)

```bash
source environment/runtime.sh
d=experiments/active-hmm/paper-matched/fig5-c64
python "$d/recovery8.py" --frozen-source "$d/measured" --run --device 0 --out "$d/replay-admission8"
```

重放 16 入场时如遇已识别的原图 prefill 申请 256 槽失败，可用下面的命令单独启动剩余 HMM，并从原始输出生成汇总。工具先校验原图错误、GPU-only 完成标记、留存的冻结训练与模型 SHA；已经存在的 HMM 目录会被保留。

```bash
python "$d/resume_hmm.py" --out "$d/replay" --device 0
```

8 入场恢复组实际完成校准 640/640、模板预热 1280/1280，随后在第一个工作流阶段完成 8 份正式回复，留下 2048 个可与源输入对应的输出 token。原图在 decode 请求撤回到只剩一条时仍无可分配设备 KV 槽而终止。[恢复组原生错误和部分输出](admission8/RESULT.md)
