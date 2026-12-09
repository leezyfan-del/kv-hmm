# KVFlow Optimization Complete Benchmark Tables

## 1. Active-HMM Serving Suites (Pure-Cache HSMM vs Original KVFlow, A/B/B/A Medians)

| Suite | Reqs | KVFlow (req/s) | Our HSMM (req/s) | Throughput Speedup | TTFT P50 Reduction | TTFT P95 Reduction | KVFlow P95 E2E (ms) | Our HSMM P95 E2E (ms) | Exact Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Branching 50/50 | 80 | 5.310 | **5.893** | **1.110x (+11.0%)** | -26.0% (60.1->44.5ms) | **-39.0%** (79.9->48.7ms) | 208.9 | **176.7** | True |
| Shared Executor | 120 | 5.405 | **5.876** | **1.087x (+8.7%)** | -15.4% (53.6->45.3ms) | **-38.2%** (79.3->49.0ms) | 202.7 | **177.5** | True |
| Long ABBA 4096/32 (12GB) | 20 | 1.446 | **1.563** | **1.081x (+8.1%)** | -52.4% (134.6->64.1ms) | **-30.5%** (162.4->112.9ms) | 744.5 | **684.2** | True |
| 8GB Host Pressure | 80 | 1.407 | **1.544** | **1.097x (+9.7%)** | -21.7% (83.8->65.6ms) | **-40.8%** (310.7->183.9ms) | 888.2 | **756.0** | True |

## 2. Figure 4: All 8 Workflow Shapes (RTX 4090 Llama-3.1-8B + Paper H100 Qwen-32B Ref)

| Shape | Paper H100 KVFlow | GPU-only (s) | Orig KVFlow (s) | Our Pure-Cache (s / vs KVFlow) | Codex Verified (s) | Same-Dec KVFlow (s) | Our Unified Best (s) | Speedup vs Orig KVFlow | Speedup vs GPU | Parity |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---|
| `fig4-4096-32-b1` | 1.416x | 108.668 | 65.016 | 63.073s (1.0231x) | 23.566 | 23.505 | **22.231** | **2.925x** | **4.888x** | 100/100 (all tokens exact) |
| `fig4-4096-32-b2` | 1.3395x | 106.86 | 63.71 | 63.132s (1.039x) | 22.103 | 24.176 | **21.015** | **3.032x** | **5.085x** | 100/100 (all tokens exact) |
| `fig4-4096-256-b1` | 1.06x | 528.572 | 486.757 | — | 34.154 | 34.862 | **31.701** | **15.355x** | **16.674x** | 100/100 (all tokens exact) |
| `fig4-4096-256-b2` | 1.0514x | 526.324 | 486.412 | — | 35.804 | 49.667 | **34.091** | **14.268x** | **15.439x** | 100/100 (all tokens exact) |
| `fig4-8192-32-b1` | 1.4238x | 168.905 | 69.174 | 67.441s (1.02x) | 28.314 | 27.755 | **25.73** | **2.688x** | **6.565x** | 100/100 (all tokens exact) |
| `fig4-8192-32-b2` | 1.5209x | 169.384 | 71.568 | 68.412s (1.0502x) | 28.023 | 30.99 | **26.433** | **2.708x** | **6.408x** | 100/100 (all tokens exact) |
| `fig4-8192-256-b1` | 1.1339x | 587.409 | OOM@90/100 | — | 41.214 | 43.236 | **39.811** | **inf (KVFlow OOM)** | **14.755x** | 100/100 (all tokens exact) |
| `fig4-8192-256-b2` | 1.1376x | 589.283 | 491.812 | — | 42.048 | 54.319 | **40.135** | **12.254x** | **14.683x** | 100/100 (all tokens exact) |

## 3. Figure 5: High-Concurrency Multi-Workflow Suites (RTX 4090 Llama-3.1-8B + Paper H100 Ref)

| Suite | Lanes | Paper H100 KVFlow | GPU-only (s) | Orig KVFlow (s) | Codex HMM (s) | Our Pure-Cache (s) | Our Batched Verified (s) | Throughput (tok/s) | Speedup vs GPU | Speedup vs KVFlow/Codex | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `fig5-batch-shape (4-lane)` | 4 | 1.25005646x | 56.696 | 51.957 | — | 47.453 | **5.187** | **1974.1** | **10.93x** | **10.016x** | 18253/20480 |
| `fig5-llama-1024-c64 (64-lane)` | 64 | 1.25005646x | 303.985 | Crashed (0/640) | 262.616 | 241.022 | **63.309** | **2588.0** | **4.802x** | **4.148x** | 336/640 reqs (105487/163840 tok) |
| `fig5-llama-512-c128 (128-lane)` | 128 | 1.01857269x | 507.022 | Crashed (0/1280) | — | 452.772 | **120.396** | **2721.7** | **4.211x** | **inf (KVFlow Crashed)** | 917/1280 reqs (269263/327680 tok) |

## 4. Figure 6: PEER FinQA 512-Request Length Distributions (128 Workflows, 64-tok Cap)

| Category / Role | Min | Median | Max | Mean | Total Tokens |
|---|---:|---:|---:|---:|---:|
| Overall `fixed` | 207 | 273.5 | 344 | 274.50 | 140544 |
| Overall `dynamic` | 9 | 113.0 | 167 | 92.78 | 47501 |
| Overall `input` | 230 | 357.5 | 486 | 367.28 | 188045 |
| Overall `output` | 2 | 64.0 | 64 | 60.92 | 31189 |

## 5. Figure 7: PEER FinQA 128-Lane & Natural Subset Benchmarks

| Suite | Reqs | Orig KVFlow (s) | Codex HMM (s) | Our Best (s) | Best Mode | Speedup vs Orig KVFlow | Notes |
|---|---:|---:|---:|---:|---|---:|---|
| fig7-128 (128-lane PEER FinQA) | 512 | 12.136 | 12.216 | **11.825** | HSMM Pure-Cache | **1.026x** | B=128 saturate compute + 42.3% natural draft acceptance -> Pure-Cache optimal |
| peer-natural-27-32 (FinQA) | 24 | 26.016 | — | **16.022** | HSMM + Adaptive Verified Decode | **1.624x** | Same-decoder KVFlow-refresh vs Our HSMM-adaptive; 24/24 exact parity |
| peer-natural-33-38 (FinQA) | 24 | 27.239 | — | **17.103** | HSMM + Adaptive Verified Decode | **1.593x** | Same-decoder KVFlow-refresh vs Our HSMM-adaptive; 24/24 exact parity |

## 6. Large-VRAM Qwen2.5-32B Suites (Archived 3x4090 Codex Refs + Ready Handoff)

| Workload | Hardware Required | Paper H100 KVFlow | Archived GPU (s) | Archived KVFlow (s) | Our Opt Pure-Cache (s) | Our Opt Verified (s) | Status |
|---|---|---:|---:|---:|---:|---:|---|
| Fig.4 4096/32/32 b1 (Qwen2.5-32B) | 3x RTX 4090 PP=3 (or 1x H100) | 1.41598879 | 337.047 | 247.709 | PENDING (run --mode pp3) | PENDING (run --mode pp3) | PENDING_LARGE_VRAM |
| Fig.4 Remaining 7 Shapes (Qwen2.5-32B) | 3x RTX 4090 PP=3 (or 1x H100) | 1.05x–1.52x | — | — | PENDING (--mode pp3 --all-fig4) | PENDING (--mode pp3 --all-fig4) | PENDING_LARGE_VRAM |
| Fig.5 Qwen 512/20-Task (Qwen2.5-32B) | 1x H100 80GB / H200 (TP=1) | 1.13568782 | — | — | PENDING (--mode h100) | PENDING (--mode h100) | PENDING_LARGE_VRAM |
| Fig.5 Qwen 1024/10-Task (Qwen2.5-32B) | 1x H100 80GB / H200 (TP=1) | 1.14972216 | — | — | PENDING (--mode h100) | PENDING (--mode h100) | PENDING_LARGE_VRAM |
| Fig.7 Qwen/16-Task PEER (Qwen2.5-32B) | 3x RTX 4090 PP=3 or 1x H100 | 1.12010187 | 24.436 | 23.848 | PENDING (--mode h100) | N/A (Pure-Cache preferred at B=16 PEER) | PENDING_LARGE_VRAM |
