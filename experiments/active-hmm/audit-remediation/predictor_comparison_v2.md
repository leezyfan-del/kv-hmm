# Fixed Offline Predictor & Strict First-Hitting CDF Evaluation (v2)

Supersedes `predictor_comparison.md` (which compared Markov-1's conditional-on-occurring stage offset MAE against HMM's quantile-thresholded distance `horizon+1`). All models below are evaluated on **strict proper scoring rules** (Next-Agent Brier, NLL, and First-Hitting CDF Brier over `H in {1,2,4,8}`) with exact per-episode state reset on held-out Test splits (`FinQA 45..99`, zero train/test overlap).

## Suite: `nat-qwen3-b4-4096-64` (Train=30 wfs, Test=10 wfs, Agents=25, Aliased Roles=4)

| Method | Top-1 Acc | Top-2 Acc | Next Brier (↓) | Aliased Top-1 | FH CDF Brier All H=4 (↓) | FH CDF Brier Aliased H=4 (↓) | FH CDF Brier Aliased H=8 (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Role-based (Unigram) | 11.11% | 22.22% | 0.9307 | 0.00% | 0.10428 | 0.11025 | 0.14321 |
| Markov-1 | 61.11% | 80.00% | 0.3476 | 12.50% | 0.04851 | 0.05458 | 0.07736 |
| Markov-2 | 94.44% | 95.56% | 0.1087 | 87.50% | 0.01959 | 0.02204 | 0.03845 |
| Sparse-Markov-4 | 93.33% | 94.44% | 0.1338 | 85.00% | 0.02294 | 0.02581 | 0.04479 |
| HMM (1-clone) | 61.11% | 80.00% | 0.3477 | 12.50% | 0.05141 | 0.05667 | 0.10286 |
| Cloned-HMM Model A (locked c=4) | 94.44% | 96.67% | 0.1239 | 87.50% | 0.02344 | 0.02345 | 0.05771 |
| Cloned-HMM Model C (Dirichlet R=10, c=4) | 93.33% | 96.67% | 0.1451 | 85.00% | 0.02588 | 0.02679 | 0.06255 |
| Cloned-HMM Model C (Dirichlet R=10, c=6) | 93.33% | 96.67% | 0.1546 | 85.00% | 0.02691 | 0.02696 | 0.06204 |
| Oracle | 100.00% | 100.00% | 0.0000 | 100.00% | 0.00000 | 0.00000 | 0.00000 |

**Shared-Role Conditional Divergence (`TV`):**

- **`s1_SharedNormalizer`** (3 histories, mean pairwise TV = **1.000**): `s0_Accounting` -> `s2_Accounting` (100%, n=2), `s0_Macro` -> `s2_Macro` (75%, n=4), `s0_Valuation` -> `s2_Valuation` (100%, n=3)
- **`s3_SharedQuantAuditor`** (3 histories, mean pairwise TV = **0.889**): `s2_Accounting` -> `s4_Accounting` (100%, n=2), `s2_Macro` -> `s4_Macro` (67%, n=3), `s2_Valuation` -> `s4_Valuation` (100%, n=4)
- **`s5_SharedRiskGate`** (3 histories, mean pairwise TV = **1.000**): `s4_Accounting` -> `s6_Accounting` (67%, n=3), `s4_Macro` -> `s6_Macro` (100%, n=2), `s4_Valuation` -> `s6_Valuation` (100%, n=4)
- **`s7_SharedCompliance`** (4 histories, mean pairwise TV = **0.917**): `s6_Accounting` -> `s8_Accounting` (100%, n=2), `s6_Credit` -> `s8_Valuation` (50%, n=2), `s6_Macro` -> `s8_Macro` (100%, n=2), `s6_Valuation` -> `s8_Valuation` (100%, n=4)

## Suite: `nat-qwen3-b4-8192-32` (Train=30 wfs, Test=10 wfs, Agents=25, Aliased Roles=4)

| Method | Top-1 Acc | Top-2 Acc | Next Brier (↓) | Aliased Top-1 | FH CDF Brier All H=4 (↓) | FH CDF Brier Aliased H=4 (↓) | FH CDF Brier Aliased H=8 (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Role-based (Unigram) | 11.11% | 22.22% | 0.9315 | 0.00% | 0.10471 | 0.11070 | 0.14502 |
| Markov-1 | 64.44% | 73.33% | 0.3543 | 20.00% | 0.04944 | 0.05562 | 0.07976 |
| Markov-2 | 96.67% | 96.67% | 0.0769 | 92.50% | 0.01675 | 0.01884 | 0.03654 |
| Sparse-Markov-4 | 96.67% | 96.67% | 0.0769 | 92.50% | 0.01674 | 0.01883 | 0.03649 |
| HMM (1-clone) | 64.44% | 73.33% | 0.3544 | 20.00% | 0.05230 | 0.05768 | 0.10543 |
| Cloned-HMM Model A (locked c=4) | 96.67% | 96.67% | 0.0886 | 92.50% | 0.02023 | 0.02012 | 0.05454 |
| Cloned-HMM Model C (Dirichlet R=10, c=4) | 96.67% | 97.78% | 0.0864 | 92.50% | 0.02009 | 0.02022 | 0.05578 |
| Cloned-HMM Model C (Dirichlet R=10, c=6) | 96.67% | 97.78% | 0.0937 | 92.50% | 0.02086 | 0.02023 | 0.05337 |
| Oracle | 100.00% | 100.00% | 0.0000 | 100.00% | 0.00000 | 0.00000 | 0.00000 |

**Shared-Role Conditional Divergence (`TV`):**

- **`s1_SharedNormalizer`** (4 histories, mean pairwise TV = **1.000**): `s0_Accounting` -> `s2_Accounting` (100%, n=2), `s0_Credit` -> `s2_Credit` (100%, n=3), `s0_Macro` -> `s2_Macro` (100%, n=3), `s0_Valuation` -> `s2_Valuation` (100%, n=2)
- **`s3_SharedQuantAuditor`** (4 histories, mean pairwise TV = **0.833**): `s2_Accounting` -> `s4_Accounting` (100%, n=2), `s2_Credit` -> `s4_Credit` (67%, n=3), `s2_Macro` -> `s4_Macro` (67%, n=3), `s2_Valuation` -> `s4_Valuation` (100%, n=2)
- **`s5_SharedRiskGate`** (4 histories, mean pairwise TV = **0.917**): `s4_Accounting` -> `s6_Accounting` (100%, n=2), `s4_Credit` -> `s6_Macro` (50%, n=2), `s4_Macro` -> `s6_Macro` (100%, n=2), `s4_Valuation` -> `s6_Valuation` (100%, n=4)
- **`s7_SharedCompliance`** (3 histories, mean pairwise TV = **1.000**): `s6_Accounting` -> `s8_Accounting` (100%, n=2), `s6_Macro` -> `s8_Macro` (100%, n=3), `s6_Valuation` -> `s8_Valuation` (100%, n=4)

## Suite: `nat-peer-qwen3-c32` (Train=24 wfs, Test=32 wfs, Agents=48, Aliased Roles=0)

| Method | Top-1 Acc | Top-2 Acc | Next Brier (↓) | Next NLL (↓) | FH CDF Brier All H=2 (↓) | FH CDF Brier All H=4 (↓) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Role-based (Unigram) | 3.12% | 6.25% | 0.9792 | 3.8712 | 0.03356 | 0.04146 |
| Markov-1 | 100.00% | 100.00% | 0.0006 | 0.0242 | 0.00000 | 0.00000 |
| Markov-2 | 100.00% | 100.00% | 0.0006 | 0.0242 | 0.00000 | 0.00000 |
| Sparse-Markov-4 | 100.00% | 100.00% | 0.0006 | 0.0242 | 0.00000 | 0.00000 |
| HMM (1-clone) | 100.00% | 100.00% | 0.0022 | 0.0477 | 0.00032 | 0.00251 |
| Cloned-HMM Model A (locked c=1) | 100.00% | 100.00% | 0.0022 | 0.0477 | 0.00032 | 0.00251 |
| Cloned-HMM Model C (Dirichlet R=10, c=4) | 100.00% | 100.00% | 0.0006 | 0.0246 | 0.00019 | 0.00209 |
| Cloned-HMM Model C (Dirichlet R=10, c=6) | 100.00% | 100.00% | 0.0006 | 0.0246 | 0.00019 | 0.00208 |
| Oracle | 100.00% | 100.00% | 0.0000 | 0.0000 | 0.00000 | 0.00000 |

