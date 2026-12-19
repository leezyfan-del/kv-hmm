# Rigorous Error Decomposition & EM Optimization Diagnostics (Section IX)

**Artifact Provenance:**
- Summary table (`25` seeds × `N in {60,600,5000}` × `c in {4,5,6,8}`): [`audit_v2/results/empirical_optimization_gap.csv`](../results/empirical_optimization_gap.csv)
- Per-seed raw diagnostics: [`audit_v2/results/empirical_optimization_gap_raw.csv`](../results/empirical_optimization_gap_raw.csv)
- Saved `c=4` success vs. failure mechanistic case studies: [`audit_v2/results/c4_mechanistic_cases.json`](../results/c4_mechanistic_cases.json)
- Reproduction script: [`audit_v2/scripts/diagnose_em_optimization.py`](../scripts/diagnose_em_optimization.py)

---

## 1. Rigorous Risk Decomposition & Why $R(Q_{\text{EM}}) - R(Q_{\text{emp}})$ Can Be Negative

Let $R^* = R_{\text{Bayes}}$ be the Bayes-optimal population Brier risk, $R_c^*$ the optimal population risk achievable with $c$ clones, $Q_{\text{emp}}$ the unsmoothed empirical exit matrix on training dataset $\mathcal{D}$, and $Q_{\text{EM}}$ the exit matrix induced by the trained Cloned HMM.

1. **Exact Representation vs. Excess-Over-Capacity Decomposition (Always Non-Negative):**
   $$
   R(Q_{\text{EM}}) - R^* = \underbrace{\big[R_c^* - R^*\big]}_{\text{Representation / Approximation Gap} \ge 0} + \underbrace{\big[R(Q_{\text{EM}}) - R_c^*\big]}_{\text{Residual Excess Risk} \ge 0}.
   $$
2. **Algebraic Identity Relative to $Q_{\text{emp}}$ when $c \ge B$ (Cross-Term Can Be Negative!):**
   Since population multiclass Brier satisfies $R(\widehat{Q}) = R^* + \frac{1}{B}\|\widehat{Q} - Q\|_F^2$ under uniform entry distribution, expanding $Q_{\text{EM}} - Q = (Q_{\text{EM}} - Q_{\text{emp}}) + (Q_{\text{emp}} - Q)$ gives the **exact algebraic identity**:
   $$
   R(Q_{\text{EM}}) - R(Q_{\text{emp}}) = \underbrace{\frac{1}{B}\|Q_{\text{EM}} - Q_{\text{emp}}\|_F^2}_{\ge 0} + \underbrace{\frac{2}{B}\big\langle Q_{\text{EM}} - Q_{\text{emp}},\, Q_{\text{emp}} - Q \big\rangle_F}_{\text{Cross-Term (sign indefinite)}}.
   $$
   - **When is the cross-term zero?** Only in expectation if $Q_{\text{EM}} - Q_{\text{emp}}$ is uncorrelated with the finite-sample fluctuation $Q_{\text{emp}} - Q$ — which is **violated** whenever additive smoothing (`smoothing / S`) shrinks $Q_{\text{EM}}$ slightly toward uniform (in the opposite direction of $Q_{\text{emp}} - Q$ on extreme noisy draws, analogous to James-Stein shrinkage!).
   - **Empirical proof that $R(Q_{\text{EM}}) - R(Q_{\text{emp}})$ is frequently negative:** In `empirical_optimization_gap.csv`, at `c = 6` and `c = 8`, `R(Q_EM) - R(Q_emp) < 0` on **60%–88% of independent datasets** (`N=60: 88%`, `N=600: 84%`, `N=5000: 76%`), with exact numerical identity verification `|diff - (fro_term + cross_term)| < 1e-14` on every single seed!
   - **Terminology discipline:** Therefore, we **NEVER** call $R(Q_{\text{EM}}) - R(Q_{\text{emp}})$ a "non-negative optimization gap." Instead we distinguish five distinct quantities:
     1. *Approximation / Representation Error:* $R_c^* - R^* \ge 0$.
     2. *Empirical Statistical Estimation Error (of $Q_{\text{emp}}$):* $R(Q_{\text{emp}}) - R^* \ge 0$.
     3. *Empirical Optimization Gap (strictly $\ge 0$ on training objective):*
        - Conditional exit KL gap: $\ell_{\text{emp}} - \ell_{\text{EM}} = \sum_{i=1}^B n_i\,\mathrm{KL}(Q_{\text{emp}}[i,:] \,\|\, Q_{\text{EM}}[i,:]) \ge 0$.
        - Full-trajectory MAP-EM gap: $\mathcal{L}_{\text{MAP}}(\theta_{\text{ref}}) - \mathcal{L}_{\text{MAP}}(\theta_{\text{EM}})$, where $\theta_{\text{ref}}$ is the exact count-scaled 1-to-1 branch-to-clone feasible Cloned HMM under identical `smoothing / S` and right-censored terminal rows.
     4. *Population Excess Risk:* $R(Q_{\text{EM}}) - R^* \ge 0$.
     5. *Generalization Gap:* Population risk minus empirical training Brier.

---

## 2. Training-Objective Optimization Gaps & Testing Hypotheses H1–H4 (`25` Paired Seeds)

From [`empirical_optimization_gap.csv`](../results/empirical_optimization_gap.csv) (`B=4, L=4, R=10, Dirichlet(1.0), max_iter=150, smoothing=0.05`):

| $N_{\text{train}}$ | `c` | Cond. KL Gap ($\sum n_i \mathrm{KL}$) | KL / Traj (nats) | Full-Traj LL Gap ($\theta_{\text{ref}} - \theta_{\text{EM}}$) | Full-Traj MAP Gap | $\|Q_{\text{EM}} - Q_{\text{emp}}\|_F$ | Near-MLE Rate (`KL/N<0.01`) | $R(Q_{\text{EM}}) - R(Q_{\text{emp}})$ | Neg. Rate | Min Pair L1 | Eff. Rank |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 60 | 4 | `10.310` | `0.17183` | `+10.404` | `+10.568` | `0.7476` | **12.0%** | `+0.171658` | 12% | `0.394` | `3.11` |
| 60 | 5 | `3.685` | `0.06142` | `+3.869` | `+4.463` | `0.2799` | 68.0% | `+0.063865` | 48% | `1.214` | `3.65` |
| 60 | 6 | `0.559` | `0.00931` | `+0.786` | `+1.601` | `0.0414` | **96.0%** | `+0.007291` | 80% | `1.638` | `3.93` |
| 60 | 8 | `0.231` | `0.00385` | `+0.512` | `+1.504` | `0.0274` | **96.0%** | `+0.006519` | 88% | `1.670` | `3.93` |
| 600 | 4 | `94.923` | `0.15820` | `+95.751` | `+99.714` | `0.5765` | **32.0%** | `+0.126503` | 20% | `0.607` | `3.32` |
| 600 | 5 | `5.736` | `0.00956` | `+6.904` | `+12.875` | `0.0346` | **96.0%** | `+0.007485` | 56% | `1.697` | `3.95` |
| 600 | 6 | **`0.003`** | **`0.00000`** | `+1.503` | `+9.173` | **`0.0003`** | **100.0%** | **`-0.000003`** | 80% | `1.776` | `3.99` |
| 600 | 8 | **`0.002`** | **`0.00000`** | `+2.244` | `+13.535` | **`0.0003`** | **100.0%** | **`-0.000004`** | 84% | `1.774` | `3.99` |
| 5000 | 4 | `828.762` | `0.16575` | **`+829.803`** | **`+836.865`** | `0.5855` | **32.0%** | `+0.127691` | 20% | `0.585` | `3.31` |
| 5000 | 5 | `99.295` | `0.01986` | `+100.863` | `+111.860` | `0.0689` | 92.0% | `+0.015022` | 44% | `1.639` | `3.91` |
| 5000 | 6 | **`0.002`** | **`0.00000`** | `+2.064` | `+16.618` | **`0.0001`** | **100.0%** | **`-0.000001`** | 60% | `1.788` | `3.99` |
| 5000 | 8 | **`0.000`** | **`0.00000`** | `+3.092` | `+24.836` | **`0.0001`** | **100.0%** | **`-0.000000`** | 76% | `1.789` | `3.99` |

*(Note: Why is `full_MAP_gap` `+9.2` to `+24.8` at `c=6,8` even when `KL_gap = 0.000`? Because EM distributes branch flow softly across multiple redundant clones rather than concentrating 100% onto 4 single clones and zeroing out the extra `c - 4` clones, incurring a tiny `~0.003` nats/traj prior penalty from the Dirichlet pseudocount log-barrier — whereas `c=4`'s `+836.9` nats gap is a genuine `~0.167` nats/traj likelihood deficit from collapsed branches!)*

### Verdict on Hypotheses H1–H4
- **H1 (SUPPORTED):** `c=4` has full representation capacity (Seed 0 achieves `KL/traj = 1.1e-7`, `BS = 0.1875`), yet 68% of `N=600` and `N=5000` runs remain far from the empirical MLE (`KL/traj ≈ 0.16`, `full_MAP_gap = +99.7` to `+836.9` nats).
- **H2 (SUPPORTED):** Raising $c > B$ raises near-MLE recovery from `32%` (`c=4`) to `92–96%` (`c=5`) and **`100.0%`** (`c=6, 8` at `N=600, 5000`; `96%` at `N=60`).
- **H3 (SUPPORTED):** At `c=8`, $\|Q_{\text{EM}} - Q_{\text{emp}}\|_F \le 0.0003$ and $|R(Q_{\text{EM}}) - R(Q_{\text{emp}})| \le 4\times 10^{-6}$ at $N \ge 600$, confirming that virtually 100% of remaining excess risk over $R_{\text{Bayes}}$ matches finite-sample empirical estimation variance (Proposition 4).
- **H4 (SUPPORTED):** Increasing $N$ by **8.3×** (`600 -> 5000`) at `c=4` fails to improve either near-MLE rate (`32% -> 32%`) or Brier (`0.3145 -> 0.3145`), ruling out finite-sample insufficiency and isolating training optimization as the bottleneck.

---

## 3. Direct Mechanistic Evidence of Clone Collision at `c = 4` (`c4_mechanistic_cases.json`)

Comparing saved **Seed 0 (`SUCCESS`)** vs. **Seed 1 (`FAILED_LOCAL_OPT`)** at `N=600, c=4, L=4` provides direct quantitative evidence of **branch-to-clone collision**:

| Diagnostic Metric (at Corridor Exit `SharedTool_4`) | Seed 0 (`SUCCESS`) | Seed 1 (`FAILED_LOCAL_OPT`) |
| :--- | :--- | :--- |
| **Branch-Conditioned Exit Posteriors `P(Z_4 = k | B = b)`** | `B=0 -> clone 1 (0.911)`<br>`B=1 -> clone 2 (0.881)`<br>`B=2 -> clone 3 (0.951)`<br>`B=3 -> clone 0 (0.900)` | **`B=0 -> clone 3 (0.933)`**<br>`B=1 -> clone 2 (0.903)`<br>`B=2 -> clone 1 (0.927)`<br>**`B=3 -> clone 3 (0.940)` (COLLISION!)** |
| **Clone Marginal Occupancy** | `[0.241, 0.252, 0.232, 0.274]` (balanced) | `[0.025, 0.246, 0.240, 0.490]` (**clone 0 orphaned, clone 3 doubled!**) |
| **Min Pairwise Posterior $L_1$ Distance** | **`1.7366`** (near max `2.0`) | **`0.0154`** (Branches 0 & 3 indistinguishable!) |
| **Effective Rank of `post_exit_4x4`** | **`3.99`** | **`2.99`** (lost 1 full rank!) |
| **Branch Mutual Information $I(B; Z_l)$ across $l=1..4$** | `[1.763, 1.611, 1.532, 1.439]` bits | `[1.361, 1.304, 1.238, 1.145]` bits |
| **Learned Exit Predictions `Q_em[0,:]` & `Q_em[3,:]`** | `[0.881, 0.038, 0.044, 0.038]` & `[0.040, 0.020, 0.053, 0.887]` | **`[0.503, 0.039, 0.020, 0.438]`** & **`[0.507, 0.037, 0.015, 0.441]`** (50/50 merged!) |
| **Training Full-Traj Log-Likelihood Plateau** | **`-1110.42` nats** | **`-1223.82` nats** (`-113.4` nats deficit!) |
| **Cond. KL / Traj & Population Brier** | `KL/N = 1.1e-7`, `BS = 0.1875`, `Top-1 = 90.0%` | `KL/N = 0.2398`, `BS = 0.3760` (right on rank-3 floor `0.3744`!), `Top-1 = 68.3%` |

Because `min_pair_post_l1 = 0.0154`, `occ_exit = [0.025, 0.246, 0.240, 0.490]`, `eff_rank = 2.99`, and `ll_history` plateaus `113.4` nats below the verified feasible global optimum, we have direct quantitative evidence to describe this failure mechanism as **clone collision at a suboptimal EM fixed point (local optimum)** — while noting carefully that we do not claim a Hessian-verified saddle point.
