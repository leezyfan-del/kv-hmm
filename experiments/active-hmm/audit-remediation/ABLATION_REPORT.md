# Mechanism Ablation & Raw-KVFlow Overhead Report (Questions 2 & 3)

A dash indicates that a counter was unavailable. Native counters include warm-up.

## `ablation-nat-qwen3-b4-4096-64`

| Arm | n | Mean ± SD (s) | Speedup vs First Arm | Mean Cached Toks | Mean Host Hit | Mean HMM Prefetch Toks | Mean D2H Writes | Mean Wait (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hicache-lru` | 5 | 185.331 ± 14.624 | 1.0000× | 393537 | — | — | — | 10259.9 |
| `ablation-evict-only` | 5 | 175.200 ± 26.692 | 1.0578× | 406841 | — | — | — | 10056.8 |
| `ablation-evict-prefetch` | 5 | 174.557 ± 39.493 | 1.0617× | 408873 | — | 8995 | — | 9879.5 |
| `hmm-full` | 5 | 172.933 ± 38.371 | 1.0717× | 409600 | — | 1018 | — | 9782.5 |

## `nat-peer-qwen3-c32`

| Arm | n | Mean ± SD (s) | Speedup vs First Arm | Mean Cached Toks | Mean Host Hit | Mean HMM Prefetch Toks | Mean D2H Writes | Mean Wait (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `hicache-lru` | 10 | 8.832 ± 2.949 | 1.0000× | 196777 | — | — | — | 79301.0 |
| `ablation-evict-only` | 10 | 8.623 ± 3.104 | 1.0242× | 196697 | — | — | — | 119907.4 |
| `ablation-evict-prefetch` | 10 | 7.945 ± 0.763 | 1.1116× | 196678 | — | 3651 | — | 111527.3 |
| `hmm-full` | 10 | 8.436 ± 2.638 | 1.0469× | 196608 | — | 7258 | — | 115481.6 |

