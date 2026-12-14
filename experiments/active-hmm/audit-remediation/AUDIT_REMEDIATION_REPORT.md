# KVFlow-HSMM Audit Remediation Report

- **Audit Verification**: `789/840` checks passed (`failed=51`).
- **Worktrees (clean `git status --porcelain == ""`)**:
  - `runtime/kvflow-repaired-baseline`: `921212422b54869a9f25e2d85abe3769488fceb2`
  - `runtime/kvflow-hsmm-audited`: `648af1c9270e82fadd239d5eb558da89b79bf27e`
- **Execution Discipline**: `disable_cuda_graph == False` (CUDA Graph ON) across 100% of runs; 10 independent interleaved odd/even repetitions per suite; strict FinQA Train (`0..29`) / Val (`30..44`) / Test (`45..99`) split with `test_files_read: false`.

## Table 1: Pure Same-Decoder KV Cache Speedup (`std`)

| suite | gpu_std_s | kvflow_repaired_std_s | hmm_std_s | cache_speedup_vs_kvflow | speedup_vs_gpu |
| --- | --- | --- | --- | --- | --- |
| nat-qwen3-b4-8192-12 | N/A | N/A | N/A | N/A | N/A |
| nat-qwen3-b4-8192-32 | 149.243 ± 0.551 | 92.238 ± 0.704 | 93.875 ± 0.519 | 0.983× ± 0.005 | 1.590× ± 0.006 |
| nat-qwen3-b4-4096-64 | 134.936 ± 1.196 | 111.809 ± 1.547 | 108.192 ± 1.502 | 1.033× ± 0.008 | 1.247× ± 0.010 |
| fig4-8192-32-b2 | 141.685 ± 1.126 | 85.353 ± 1.082 | 84.691 ± 0.930 | 1.008× ± 0.012 | 1.673× ± 0.017 |

## Table 2: Same-Decoder Speculative Cache Speedup & Mechanism Telemetry

| suite | decoder | kvflow_s | hmm_s | cache_speedup | kvflow_wait_ms | hmm_wait_ms | hmm_h2d_prefetch_tokens | hmm_cached_tokens | hmm_accept_per_verify | no_free_slots |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| nat-qwen3-b4-8192-32 | pld | 111.064 ± 1.375 | 113.372 ± 0.542 | 0.980× ± 0.008 | 2234.0 | 7009.3 | 1642 | 547117 | 1.63 | 0.0 |
| nat-qwen3-b4-8192-32 | rolespec | 101.820 ± 0.453 | 104.167 ± 0.788 | 0.978× ± 0.008 | 2080.4 | 7073.9 | 824 | 547219 | 2.03 | 0.0 |
| nat-qwen3-b4-4096-64 | pld | 156.278 ± 2.080 | 154.479 ± 2.203 | 1.012× ± 0.007 | 1301.5 | 3262.9 | 33950 | 313717 | 0.90 | 0.0 |
| nat-qwen3-b4-4096-64 | rolespec | 126.509 ± 1.519 | 124.184 ± 1.312 | 1.019× ± 0.009 | 1315.6 | 3358.7 | 27510 | 314228 | 2.04 | 0.0 |
| fig4-8192-32-b2 | pld | 57.357 ± 1.086 | 57.264 ± 0.925 | 1.002× ± 0.013 | 1576.2 | 735.3 | 765133 | 568320 | 20.27 | 0.0 |
| fig4-8192-32-b2 | adaptive | 54.842 ± 0.295 | 54.768 ± 0.654 | 1.001× ± 0.009 | 1529.3 | 574.7 | 758886 | 568320 | 21.21 | 0.0 |

## Table 3: Orthogonal Speculative Decoding (`RoleSpecModel` vs `PLD` vs `std`)

| suite | cache_policy | std_s | pld_s | rolespec_s | pld_vs_std | rolespec_vs_std |
| --- | --- | --- | --- | --- | --- | --- |
| nat-qwen3-b4-8192-12 | kvflow-repaired | N/A | N/A | N/A | N/A | N/A |
| nat-qwen3-b4-8192-12 | hmm | N/A | N/A | N/A | N/A | N/A |
| nat-qwen3-b4-8192-32 | kvflow-repaired | 92.238 ± 0.704 | 111.064 ± 1.375 | 101.820 ± 0.453 | 0.831× ± 0.006 | 0.906× ± 0.007 |
| nat-qwen3-b4-8192-32 | hmm | 93.875 ± 0.519 | 113.372 ± 0.542 | 104.167 ± 0.788 | 0.828× ± 0.004 | 0.901× ± 0.008 |
| nat-qwen3-b4-4096-64 | kvflow-repaired | 111.809 ± 1.547 | 156.278 ± 2.080 | 126.509 ± 1.519 | 0.715× ± 0.008 | 0.884× ± 0.009 |
| nat-qwen3-b4-4096-64 | hmm | 108.192 ± 1.502 | 154.479 ± 2.203 | 124.184 ± 1.312 | 0.700× ± 0.006 | 0.871× ± 0.010 |

## Table 4: Concurrent Benchmarks (`fig5-llama-1024-c64`, `nat-peer-qwen3-c32`, `fig7-128`)

| suite | gpu_std_s | kvflow_repaired_std_s | hmm_std_s | hmm_vs_kvflow_repaired | hmm_vs_gpu |
| --- | --- | --- | --- | --- | --- |
| fig5-llama-1024-c64 | 243.249 ± 1.574 | 260.680 ± 3.323 | 214.540 ± 2.241 | 1.215× ± 0.017 | 1.134× ± 0.015 |
| nat-peer-qwen3-c32 | 13.372 ± 0.176 | 13.651 ± 1.327 | 10.360 ± 0.587 | 1.321× ± 0.147 | 1.295× ± 0.081 |
| fig7-128 | 9.241 ± 0.205 | 9.692 ± 0.231 | 9.581 ± 0.216 | 1.012× ± 0.044 | 0.965× ± 0.040 |

- Raw `1224da8` on `fig5-llama-1024-c64`: `crashed` (`('Connection aborted.', RemoteDisconnected('Remote end closed connection without response'))`)

## Table 5: Output Non-Degeneracy Audit

| suite | arm | periodic_collapse_rate | mean_unique_token_ratio | corpus_distinct_4 |
| --- | --- | --- | --- | --- |
| nat-qwen3-b4-8192-32 | gpu-std | 0.0000 | 0.8825 | 0.4628 |
| nat-qwen3-b4-8192-32 | kvflow-repaired-std | 0.0000 | 0.8844 | 0.4621 |
| nat-qwen3-b4-8192-32 | hmm-std | 0.0000 | 0.8822 | 0.4662 |
| nat-qwen3-b4-4096-64 | gpu-std | 0.0000 | 0.8052 | 0.5533 |
| nat-qwen3-b4-4096-64 | kvflow-repaired-std | 0.0000 | 0.8053 | 0.5480 |
| nat-qwen3-b4-4096-64 | hmm-std | 0.0000 | 0.8048 | 0.5455 |
| nat-peer-qwen3-c32 | gpu-std | 0.0000 | 0.8624 | 0.3263 |
| nat-peer-qwen3-c32 | kvflow-repaired-std | 0.0000 | 0.8623 | 0.3236 |
| nat-peer-qwen3-c32 | hmm-std | 0.0000 | 0.8630 | 0.3258 |
| fig4-8192-32-b2 | gpu-std | 0.9900 | 0.1028 | 0.0462 |
| fig4-8192-32-b2 | kvflow-repaired-std | 0.9900 | 0.1028 | 0.0462 |
| fig4-8192-32-b2 | hmm-std | 0.9900 | 0.1028 | 0.0462 |
