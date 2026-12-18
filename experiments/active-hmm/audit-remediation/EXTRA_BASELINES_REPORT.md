# Extra Baselines Report (`HiCache-LRU` & Online `Markov-1`)

| Suite | Arm | n | Mean ± SD (s) | Mean Cached Tokens |
| :--- | :--- | ---: | ---: | ---: |
| `fig5-llama-1024-c64` | `hicache-lru` | 3 | 258.035 ± 1.999 | 1373 |
| `fig5-qwen-1024-c10` | `hicache-lru` | 1 | 156.781 ± 0.000 | 30979 |
| `fig5-qwen-512-c20` | `hicache-lru` | 1 | 169.798 ± 0.000 | 26112 |
| `nat-peer-qwen3-c32` | `hicache-lru` | 3 | 12.122 ± 0.250 | 147261 |
| `nat-peer-qwen3-c32` | `markov1-std` | 3 | 10.314 ± 0.548 | 164512 |
| `nat-qwen3-b4-4096-64` | `hicache-lru` | 3 | 115.581 ± 0.645 | 276984 |
| `nat-qwen3-b4-4096-64` | `markov1-std` | 3 | 111.316 ± 0.363 | 306774 |
| `nat-qwen3-b4-8192-32` | `hicache-lru` | 3 | 98.754 ± 0.222 | 533003 |
