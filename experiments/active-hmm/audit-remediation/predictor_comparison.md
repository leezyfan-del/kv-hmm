# Offline Predictor & Latent-History Divergence Evaluation (Question 1)

Evaluated strictly on Held-Out Test splits (`FinQA 45..99`, zero overlap with Train/Val).

## Suite: `nat-qwen3-b4-4096-64` (Train=30 wfs, Test=10 wfs, Agents=25)

| Method | Next-Agent Top-1 Acc | Next-Agent Top-2 Acc | Brier Score (↓) | First-Return MAE (↓) |
| --- | ---: | ---: | ---: | ---: |
| Role-based | 11.11% | 22.22% | 0.9307 | 6.778 |
| Markov-1 | 61.11% | 80.00% | 0.3477 | 0.198 |
| HMM (1-clone) | 65.56% | 78.89% | 0.3453 | 1.707 |
| Cloned HSMM (Ours, c=4) | 94.44% | 95.56% | 0.1340 | 1.191 |
| Oracle | 100.00% | 100.00% | 0.0000 | 0.000 |

**Shared-Role Conditional Divergence** ($P(\Delta_r \mid \text{role}, h_1) \neq P(\Delta_r \mid \text{role}, h_2)$):

- **`s1_SharedNormalizer`** (2 histories, mean pairwise TV = **1.000**): `s0_Macro` -> `s2_Macro` (75%, n=4), `s0_Valuation` -> `s2_Valuation` (100%, n=3)
- **`s3_SharedQuantAuditor`** (2 histories, mean pairwise TV = **1.000**): `s2_Macro` -> `s4_Macro` (67%, n=3), `s2_Valuation` -> `s4_Valuation` (100%, n=4)
- **`s5_SharedRiskGate`** (2 histories, mean pairwise TV = **1.000**): `s4_Accounting` -> `s6_Accounting` (67%, n=3), `s4_Valuation` -> `s6_Valuation` (100%, n=4)

## Suite: `nat-qwen3-b4-8192-32` (Train=30 wfs, Test=10 wfs, Agents=25)

| Method | Next-Agent Top-1 Acc | Next-Agent Top-2 Acc | Brier Score (↓) | First-Return MAE (↓) |
| --- | ---: | ---: | ---: | ---: |
| Role-based | 11.11% | 22.22% | 0.9315 | 6.778 |
| Markov-1 | 64.44% | 73.33% | 0.3543 | 0.207 |
| HMM (1-clone) | 63.33% | 74.44% | 0.3547 | 1.811 |
| Cloned HSMM (Ours, c=4) | 96.67% | 96.67% | 0.1048 | 1.140 |
| Oracle | 100.00% | 100.00% | 0.0000 | 0.000 |

**Shared-Role Conditional Divergence** ($P(\Delta_r \mid \text{role}, h_1) \neq P(\Delta_r \mid \text{role}, h_2)$):

- **`s1_SharedNormalizer`** (2 histories, mean pairwise TV = **1.000**): `s0_Credit` -> `s2_Credit` (100%, n=3), `s0_Macro` -> `s2_Macro` (100%, n=3)
- **`s3_SharedQuantAuditor`** (2 histories, mean pairwise TV = **0.667**): `s2_Credit` -> `s4_Credit` (67%, n=3), `s2_Macro` -> `s4_Macro` (67%, n=3)
- **`s7_SharedCompliance`** (2 histories, mean pairwise TV = **1.000**): `s6_Macro` -> `s8_Macro` (100%, n=3), `s6_Valuation` -> `s8_Valuation` (100%, n=4)

## Suite: `nat-peer-qwen3-c32` (Train=24 wfs, Test=32 wfs, Agents=48)

| Method | Next-Agent Top-1 Acc | Next-Agent Top-2 Acc | Brier Score (↓) | First-Return MAE (↓) |
| --- | ---: | ---: | ---: | ---: |
| Role-based | 3.12% | 6.25% | 0.9792 | 9.333 |
| Markov-1 | 100.00% | 100.00% | 0.0000 | 0.000 |
| HMM (1-clone) | 100.00% | 100.00% | 0.0022 | 0.312 |
| Cloned HSMM (Ours, c=1) | 100.00% | 100.00% | 0.0022 | 0.312 |
| Oracle | 100.00% | 100.00% | 0.0000 | 0.000 |

