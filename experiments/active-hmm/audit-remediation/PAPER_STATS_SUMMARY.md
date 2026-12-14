# Paper-Ready Statistical & Mechanism Telemetry Summary (Questions 3 & 4)

A dash indicates that the corresponding measurement was unavailable. Native counters reflect the service snapshot, including warm-up.

All `±` denote **Sample Standard Deviation (SD)** across independent interleaved repetitions; 95% CIs use exact Student-t critical values; p-values use **two-sided paired t-tests** over matched repetitions (`rep 1..N`).

## Suite: `fig4-8192-32-b2`

| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 10 | 141.685 ± 1.126 | [140.879, 142.490] | 0.71 | — | — |
| `hmm-adaptive` | 10 | 54.768 ± 0.654 | [54.300, 55.236] | 1.83 | — | — |
| `hmm-pld` | 10 | 57.264 ± 0.925 | [56.602, 57.925] | 1.75 | — | — |
| `hmm-std` | 10 | 84.691 ± 0.930 | [84.026, 85.356] | 1.18 | — | — |
| `kvflow-repaired-adaptive` | 10 | 54.842 ± 0.295 | [54.631, 55.053] | 1.82 | — | — |
| `kvflow-repaired-pld` | 10 | 57.357 ± 1.086 | [56.580, 58.134] | 1.74 | — | — |
| `kvflow-repaired-std` | 10 | 85.353 ± 1.082 | [84.579, 86.128] | 1.17 | — | — |

- **`kvflow-repaired-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.0078×**, within-repetition ratios 1.0079 ± 0.0123× (95% CI [0.9991, 1.0167]), paired t = `2.003`, **p = `7.62e-02`**
- **`kvflow-repaired-pld` vs `hmm-pld`** (`n=10` paired), ratio of mean times **1.0016×**, within-repetition ratios 1.0017 ± 0.0128× (95% CI [0.9925, 1.0108]), paired t = `0.407`, **p = `6.94e-01`**
- **`kvflow-repaired-adaptive` vs `hmm-adaptive`** (`n=10` paired), ratio of mean times **1.0013×**, within-repetition ratios 1.0014 ± 0.0091× (95% CI [0.9949, 1.0079]), paired t = `0.463`, **p = `6.54e-01`**
- **`gpu-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.6730×**, within-repetition ratios 1.6731 ± 0.0168× (95% CI [1.6611, 1.6851]), paired t = `168.799`, **p = `4.57e-17`**
- **`gpu-std` vs `hmm-pld`** (`n=10` paired), ratio of mean times **2.4743×**, within-repetition ratios 2.4747 ± 0.0357× (95% CI [2.4492, 2.5002]), paired t = `239.675`, **p = `1.95e-18`**
- **`gpu-std` vs `hmm-adaptive`** (`n=10` paired), ratio of mean times **2.5870×**, within-repetition ratios 2.5872 ± 0.0241× (95% CI [2.5699, 2.6044]), paired t = `312.706`, **p = `1.78e-19`**

**Mechanism Telemetry (mean across reps):**

| Arm | Cached Tokens | Host Hit Tokens | HMM Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 0 | — | — | — | 0.0 | — |
| `kvflow-repaired-std` | 581631 | — | — | — | 1582.2 | — |
| `hmm-std` | 568320 | — | 761856 | — | 249.8 | — |

## Suite: `fig5-llama-1024-c64`

| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 10 | 243.249 ± 1.574 | [242.123, 244.375] | 2.63 | — | — |
| `hmm-std` | 10 | 214.540 ± 2.241 | [212.937, 216.144] | 2.98 | — | — |
| `kvflow-repaired-std` | 10 | 260.680 ± 3.323 | [258.303, 263.057] | 2.46 | — | — |

- **`kvflow-repaired-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.2151×**, within-repetition ratios 1.2151 ± 0.0171× (95% CI [1.2029, 1.2274]), paired t = `42.173`, **p = `1.18e-11`**
- **`gpu-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.1338×**, within-repetition ratios 1.1339 ± 0.0146× (95% CI [1.1235, 1.1444]), paired t = `31.521`, **p = `1.60e-10`**

**Mechanism Telemetry (mean across reps):**

| Arm | Cached Tokens | Host Hit Tokens | HMM Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 1 | — | — | — | 0.0 | — |
| `kvflow-repaired-std` | 1518 | — | — | — | 1633.2 | — |
| `hmm-std` | 402412 | — | 262955 | — | 4770276.7 | — |

## Suite: `fig7-128`

| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 10 | 9.241 ± 0.205 | [9.094, 9.388] | 55.41 | 1982.5 | 2922.0 |
| `hmm-std` | 10 | 9.581 ± 0.216 | [9.427, 9.735] | 53.44 | 2082.7 | 3057.4 |
| `kvflow-repaired-std` | 10 | 9.692 ± 0.231 | [9.527, 9.857] | 52.83 | 2065.4 | 3057.9 |

- **`kvflow-repaired-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.0116×**, within-repetition ratios 1.0124 ± 0.0439× (95% CI [0.9810, 1.0438]), paired t = `0.838`, **p = `4.24e-01`**
- **`gpu-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **0.9645×**, within-repetition ratios 0.9653 ± 0.0405× (95% CI [0.9363, 0.9942]), paired t = `-2.745`, **p = `2.27e-02`**

**Mechanism Telemetry (mean across reps):**

| Arm | Cached Tokens | Host Hit Tokens | HMM Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 150056 | — | — | — | 0.0 | — |
| `kvflow-repaired-std` | 150089 | — | — | — | 0.0 | — |
| `hmm-std` | 148663 | — | — | — | 0.0 | — |

## Suite: `nat-peer-qwen3-c32`

| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 10 | 13.372 ± 0.176 | [13.246, 13.498] | 9.57 | — | — |
| `hmm-std` | 10 | 10.360 ± 0.587 | [9.940, 10.780] | 12.35 | — | — |
| `kvflow-repaired-std` | 10 | 13.651 ± 1.327 | [12.701, 14.600] | 9.38 | — | — |

- **`kvflow-repaired-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.3176×**, within-repetition ratios 1.3212 ± 0.1468× (95% CI [1.2162, 1.4262]), paired t = `7.183`, **p = `5.18e-05`**
- **`gpu-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.2907×**, within-repetition ratios 1.2948 ± 0.0812× (95% CI [1.2367, 1.3529]), paired t = `14.118`, **p = `1.91e-07`**

**Mechanism Telemetry (mean across reps):**

| Arm | Cached Tokens | Host Hit Tokens | HMM Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 124049 | — | — | — | 0.0 | — |
| `kvflow-repaired-std` | 151189 | — | — | — | 50522.5 | — |
| `hmm-std` | 164431 | — | 5998 | — | 35540.6 | — |

## Suite: `nat-qwen3-b4-4096-64`

| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 10 | 134.936 ± 1.196 | [134.080, 135.791] | 0.74 | — | — |
| `hmm-pld` | 10 | 154.479 ± 2.203 | [152.903, 156.055] | 0.65 | — | — |
| `hmm-rolespec` | 10 | 124.184 ± 1.312 | [123.246, 125.123] | 0.81 | — | — |
| `hmm-std` | 10 | 108.192 ± 1.502 | [107.117, 109.266] | 0.92 | — | — |
| `kvflow-repaired-pld` | 10 | 156.278 ± 2.080 | [154.790, 157.766] | 0.64 | — | — |
| `kvflow-repaired-rolespec` | 10 | 126.509 ± 1.519 | [125.422, 127.595] | 0.79 | — | — |
| `kvflow-repaired-std` | 10 | 111.809 ± 1.547 | [110.703, 112.916] | 0.89 | — | — |

- **`kvflow-repaired-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.0334×**, within-repetition ratios 1.0335 ± 0.0080× (95% CI [1.0278, 1.0392]), paired t = `13.542`, **p = `2.73e-07`**
- **`kvflow-repaired-pld` vs `hmm-pld`** (`n=10` paired), ratio of mean times **1.0116×**, within-repetition ratios 1.0117 ± 0.0072× (95% CI [1.0065, 1.0168]), paired t = `5.134`, **p = `6.16e-04`**
- **`kvflow-repaired-rolespec` vs `hmm-rolespec`** (`n=10` paired), ratio of mean times **1.0187×**, within-repetition ratios 1.0187 ± 0.0095× (95% CI [1.0120, 1.0255]), paired t = `6.303`, **p = `1.41e-04`**
- **`gpu-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.2472×**, within-repetition ratios 1.2473 ± 0.0097× (95% CI [1.2404, 1.2542]), paired t = `109.029`, **p = `2.33e-15`**
- **`gpu-std` vs `hmm-pld`** (`n=10` paired), ratio of mean times **0.8735×**, within-repetition ratios 0.8736 ± 0.0091× (95% CI [0.8670, 0.8801]), paired t = `-37.870`, **p = `3.10e-11`**
- **`gpu-std` vs `hmm-rolespec`** (`n=10` paired), ratio of mean times **1.0866×**, within-repetition ratios 1.0866 ± 0.0115× (95% CI [1.0784, 1.0949]), paired t = `24.928`, **p = `1.29e-09`**

**Mechanism Telemetry (mean across reps):**

| Arm | Cached Tokens | Host Hit Tokens | HMM Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 700 | — | — | — | 0.0 | — |
| `kvflow-repaired-std` | 274944 | — | — | — | 1368.2 | — |
| `hmm-std` | 313819 | — | 30989 | — | 3321.0 | — |

## Suite: `nat-qwen3-b4-8192-32`

| Arm | n | Mean ± SD (s) | 95% CI (s) | Throughput (req/s) | Req P50 (ms) | Req P95 (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 10 | 149.243 ± 0.551 | [148.848, 149.637] | 0.67 | — | — |
| `hmm-pld` | 10 | 113.372 ± 0.542 | [112.984, 113.760] | 0.88 | — | — |
| `hmm-rolespec` | 10 | 104.167 ± 0.788 | [103.603, 104.731] | 0.96 | — | — |
| `hmm-std` | 10 | 93.875 ± 0.519 | [93.504, 94.246] | 1.07 | — | — |
| `kvflow-repaired-pld` | 10 | 111.064 ± 1.375 | [110.080, 112.048] | 0.90 | — | — |
| `kvflow-repaired-rolespec` | 10 | 101.820 ± 0.453 | [101.496, 102.145] | 0.98 | — | — |
| `kvflow-repaired-std` | 10 | 92.238 ± 0.704 | [91.734, 92.741] | 1.08 | — | — |

- **`kvflow-repaired-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **0.9826×**, within-repetition ratios 0.9826 ± 0.0055× (95% CI [0.9787, 0.9865]), paired t = `-10.068`, **p = `3.38e-06`**
- **`kvflow-repaired-pld` vs `hmm-pld`** (`n=10` paired), ratio of mean times **0.9796×**, within-repetition ratios 0.9796 ± 0.0082× (95% CI [0.9737, 0.9855]), paired t = `-7.889`, **p = `2.48e-05`**
- **`kvflow-repaired-rolespec` vs `hmm-rolespec`** (`n=10` paired), ratio of mean times **0.9775×**, within-repetition ratios 0.9775 ± 0.0078× (95% CI [0.9719, 0.9831]), paired t = `-8.883`, **p = `9.50e-06`**
- **`gpu-std` vs `hmm-std`** (`n=10` paired), ratio of mean times **1.5898×**, within-repetition ratios 1.5898 ± 0.0064× (95% CI [1.5853, 1.5944]), paired t = `416.517`, **p = `1.35e-20`**
- **`gpu-std` vs `hmm-pld`** (`n=10` paired), ratio of mean times **1.3164×**, within-repetition ratios 1.3164 ± 0.0037× (95% CI [1.3138, 1.3191]), paired t = `336.921`, **p = `9.10e-20`**
- **`gpu-std` vs `hmm-rolespec`** (`n=10` paired), ratio of mean times **1.4327×**, within-repetition ratios 1.4328 ± 0.0091× (95% CI [1.4262, 1.4393]), paired t = `210.030`, **p = `6.40e-18`**

**Mechanism Telemetry (mean across reps):**

| Arm | Cached Tokens | Host Hit Tokens | HMM Prefetch Tokens | D2H Write Ops | HiCache Wait (ms) | No Free Slots |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `gpu-std` | 700 | — | — | — | 0.0 | — |
| `kvflow-repaired-std` | 531167 | — | — | — | 2243.1 | — |
| `hmm-std` | 547219 | — | 2460 | — | 7053.2 | — |

