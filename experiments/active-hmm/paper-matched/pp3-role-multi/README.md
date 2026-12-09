# 三阶流水线的多请求角色 HMM

从交付版 c97fc50 分离的 `e66c0b4e98eea51714d58c8889787671864856a6` 为角色 HMM 增加显式 `--hmm-cache-pp-sync`。三阶使用同一有序到达时间。每次 host 写入和 H2D 加载在下一项缓存决策前确认完成，各 rank 可以执行预测预取、按角色距离保护设备前缀和收紧准入。传输按操作串行确认会减少异步重叠。多 rank 启动时用一次最小值和一次最大值归约确认公共的设备／请求容量，并按三个 rank 中最小的 host 槽数准入，保留原有物理层跨度。全部 rank 使用 FCFS、eager、单机 TP=DP=1、PP3、page size 1、write-through。该模式禁用 host lookahead、外部存储与验证解码。[实验源树](../../../../runtime/kvflow-hmm-pp3-multi/python/sglang/srt/hmm_shadow/ACTIVE.md)

CPU 测试在原生 `Scheduler.event_loop_pp` 上使用三个并行线程，模拟三个 rank 的相邻请求包与张量环。16 个具有独立 RID 的请求分布于两个八行窗口，均完成 prefill 和 decode。测试还故意制造行顺序、相同总长度下的逐行长度、prefill 区间、窗口、队列、目标与 holding 优先级差异，均在目标前向前拒绝。另有延时传输回执、超时、host 容量统一、原单请求 PP3、投机单行回退、Radix 所有权回归。22 个 CPU 用例通过。这里报告的是 CPU 协议测试，GPU 批量和实际共驻请求数应分别读取真实三卡记录中的 `pp_role_max_batch` 和 `pp_role_max_live`。[测试输出](cpu-tests.log)
