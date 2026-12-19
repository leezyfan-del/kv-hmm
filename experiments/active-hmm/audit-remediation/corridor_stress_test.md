# Multi-Step Shared Corridor Stress Test (`Markov-k` vs `Cloned HMM`)

4 branching workflows (`Macro`, `Valuation`, `Credit`, `Accounting`) share `L` consecutive tool roles (`SharedTool_1 -> ... -> SharedTool_L`) before diverging back to domain-specific `Analyst` roles (Train=60, Test=40, branch-switch noise=5%).

## Corridor-Exit Next-Agent Top-1 Accuracy & Brier Score (Held-Out Test)

| Corridor Length `L` | `|A|` | Markov-1 Exit Acc (Brier) | Markov-2 Exit Acc (Brier) | Markov-3 Exit Acc (Brier) | **Cloned HMM (c=4) Exit Acc (Brier)** | State Space (`M2` / `M3` / `Cloned`) |
| :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=1` | 13 | 30.0% (0.752) | 92.5% (0.142) | 92.5% (0.142) | **92.5% (0.142)** | 169 / 2,197 / **52** |
| `L=2` | 14 | 17.5% (0.765) | 17.5% (0.765) | 90.0% (0.180) | **90.0% (0.180)** | 196 / 2,744 / **56** |
| `L=3` | 15 | 32.5% (0.764) | 32.5% (0.764) | 32.5% (0.764) | **90.0% (0.196)** | 225 / 3,375 / **60** |
| `L=4` | 16 | 30.0% (0.744) | 30.0% (0.744) | 30.0% (0.744) | **70.0% (0.277)** | 256 / 4,096 / **64** |

