# Result Consistency & Budget-Control Audit (Issue 1)

**Artifact Provenance:**
- Claim map: [`audit_v2/results/claim_map.csv`](../results/claim_map.csv)
- Unified 30-seed reconciled benchmark: [`audit_v2/results/reconciled_results.csv`](../results/reconciled_results.csv)
- Per-seed raw log: [`audit_v2/results/raw_per_seed_results.csv`](../results/raw_per_seed_results.csv)
- Reproduction script: [`audit_v2/scripts/audit_result_consistency.py`](../scripts/audit_result_consistency.py)

---

## 1. Executive Summary: Why Four Different Numbers Appeared for `B=4, L=4, c=4, N=600`

Every discrepancy in the Round-1 reports (`85.67%`, `77.0%`, `74.1%`, `79.2%` accuracy; and `0.22547`, `0.27503`, `0.2819`, `0.2820`, `0.3112` Brier) was traced line-by-line to its exact CSV row, script, seed set, and EM budget. **Zero reporting errors, zero protocol mix-ups, zero model-implementation mismatches, and zero population-vs-test metric conflations occurred.** Instead, the spread reflects two compounding factors:

1. **Different EM restart/iteration budgets and stopping tolerances** across Round-1 sub-experiments (`R=15×200` in Exp 5 vs `R=10×150` in Exp 1/2/3 vs `R=20×150` in Exp 3).
2. **High intrinsic optimization variance at the boundary capacity `c = B = 4`**, where each seed lands in either a near-MLE global solution (`90.0%` acc, `BS ≈ 0.188`) or a clone-collision local optimum (`~68.3%` acc, `BS ≈ 0.375`), giving a per-seed standard deviation of `~0.09–0.11` (meaning a 20–30 seed mean fluctuates by `±3–4 pp` across disjoint seed blocks!).

---

## 2. Complete Claim-to-Source Mapping (`claim_map.csv`)

| Claim ID | Round-1 Report & Lines | Source CSV | `c` | `N_train` | Data Seeds (`n`) | Budget (`R × max_iter`, `tol`) | Metric Type | Accuracy | Brier |
| :--- | :--- | :--- | ---: | ---: | :--- | :--- | :--- | ---: | ---: |
| `C1_theory_N600_c4` | `theoretical_analysis.md:L74`, `paper_ready_tables.tex:L43` | `theory_brier_curves.csv` | 4 | 600 | `72000..72019` (`20`) | `R=15 × 200`, `tol=1e-7` | Exact pop | **85.67%** | **0.22547** |
| `C2_theory_N5000_c4` | `theoretical_analysis.md:L74,79`, `limitations.md:L10` | `theory_brier_curves.csv` | 4 | 5000 | `72000..72009` (**`10`**) | `R=15 × 200`, `tol=1e-7` | Exact pop | **81.33%** | **0.27503** |
| `C3_exp1_N600_c4_R10` | `corridor_extended_results.md:L24`, `limitations.md:L9` | `exp1_summary.csv` | 4 | 600 | `10000..10029` (`30`) | `R=10 × 150`, `tol=1e-7` | Exact pop | **77.00%** | **0.30072** |
| `C4_exp2_N600_c4_R10` | `corridor_extended_results.md:L40` | `exp2_clone_summary.csv` | 4 | 600 | `20000..20019` (`20`) | `R=10 × 150`, `tol=1e-7` | Exact pop | **75.92%** | **0.31124** |
| `C5_exp3_R10_train_ll` | `corridor_extended_results.md:L61,62,66` | `exp3_restarts_summary.csv` | 4 | 600 | `40000..40029` (`30`) | `R=10 × 150`, `tol=1e-7` | Exact pop | **74.11%** | **0.32575** |
| `C6_exp3_R20_train_ll` | `corridor_extended_results.md:L67`, `paper_ready_section.tex:L60` | `exp3_restarts_summary.csv` | 4 | 600 | `40000..40029` (`30`) | `R=20 × 150`, `tol=1e-7` (train LL) | Exact pop | **79.17%** | **0.28194** |
| `C7_exp3_R20_val_ll` | `corridor_extended_results.md:L67`, `paper_ready_section.tex:L60` | `exp3_restarts_summary.csv` | 4 | 600 | `40000..40029` (`30`) | `R=20 × 150`, `tol=1e-7` (val LL) | Exact pop | **79.17%** | **0.28202** |
| `C8_exp3_budget_10x150` | `corridor_extended_results.md:L66`, `paper_ready_tables.tex:L53` | `exp3_budget_summary.csv` | 4 | 600 | `40000..40029` (`30`) | `R=10 × 150`, `tol=1e-8` (diff init seed) | Exact pop | **79.17%** | **0.28192** |
| `C9_exp3_budget_1x1500` | `corridor_extended_results.md:L66`, `paper_ready_tables.tex:L53` | `exp3_budget_summary.csv` | 4 | 600 | `40000..40029` (`30`) | `R=1 × 1500`, `tol=1e-8` (stopped ~433) | Exact pop | **66.89%** | **0.38871** |
| `C10_theory_N600_c8` | `theoretical_analysis.md:L75-79` | `theory_brier_curves.csv` | 8 | 600 | `72000..72019` (`20`) | `R=15 × 200`, `tol=1e-7` | Exact pop | **90.00%** | **0.18789** |

**Key Audit Findings Answering Questions 1–8 of Issue 1:**
- **Different EM budgets?** YES — `85.67%` (`0.22547`) used `R=15, max_iter=200`, whereas `77.0%`/`75.9%`/`74.1%` used `R=10, max_iter=150`, and `79.17%` (`0.2819`) used `R=20` or `tol=1e-8` with a different init-seed offset.
- **Different data/init seeds?** YES — Round-1 scripts used disjoint seed blocks (`10000+`, `20000+`, `40000+`, `72000+`), which mattered heavily at `c=4` because `SD ≈ 0.10` across seeds.
- **Different model implementation / protocol / metric?** NO — all 10 claims used `corridor_core.ClonedHMM`, `Protocol B`, `dirichlet_1.0`, `smoothing=0.05`, and exact population exit metrics.
- **`N=5000` sample size caveat:** Round-1 `theory_brier_curves.csv` used only **10 data seeds** (`72000..72009`, `R=15, max_iter=200`) at `N=5000`, which explains why `N=5000, c=4` (`81.33%`, `BS=0.27503`) appeared slightly worse than `N=600, c=4` (`85.67%`, `20 seeds`).

---

## 3. Unified Strictly-Paired Reconciled Benchmark (`B=4, L=4, 30 Paired Seeds`)

All models share the **exact same 30 paired Protocol B training/test datasets** (`Dirichlet(1.0)`, `smoothing=0.05`, `max_iter=150`, `tol=1e-7`, restart selection strictly by training log-likelihood):

| `N_train` | Model / `c` | `R` | Mean Actual Iters | Wall Time (s) | Pop Exit Top-1 (%) | Pop Exit Brier (95% CI) | Success Rate (`>=85%`) |
| ---: | :--- | ---: | ---: | ---: | ---: | :--- | ---: |
| 60 | `Empirical-Freq(Q_emp)` | — | 0.0 | 0.00 | **90.00%** | `0.198916 [0.197346, 0.200526]` | 100.0% |
| 60 | `Cloned-HMM (c=4)` | 1 | 150.0 | 0.15 | 55.33% | `0.497748 [0.463855, 0.531993]` | 0.0% |
| 60 | `Cloned-HMM (c=4)` | 10 | 1491.9 | 1.45 | 69.78% | `0.380661 [0.367101, 0.389240]` | 6.7% |
| 60 | `Cloned-HMM (c=4)` | 20 | 2987.9 | 2.88 | 71.22% | `0.353310 [0.327527, 0.376853]` | 16.7% |
| 60 | `Cloned-HMM (c=5)` | 10 | 1498.4 | 1.45 | 85.67% | `0.235983 [0.211146, 0.262132]` | 80.0% |
| 60 | `Cloned-HMM (c=6)` | 10 | 1500.0 | 1.45 | 87.83% | `0.224560 [0.204505, 0.250529]` | 90.0% |
| 60 | `Cloned-HMM (c=8)` | 10 | 1498.7 | 1.48 | **90.00%** | **`0.198778 [0.197177, 0.200449]`** | **100.0%** |
| 600 | `Empirical-Freq(Q_emp)` | — | 0.0 | 0.00 | **90.00%** | `0.187982 [0.187825, 0.188151]` | 100.0% |
| 600 | `Cloned-HMM (c=4)` | 1 | 123.5 | 0.21 | 65.44% | `0.400602 [0.381781, 0.425685]` | 0.0% |
| 600 | `Cloned-HMM (c=4)` | 10 | 1210.2 | 2.09 | **77.00%** | `0.300628 [0.269148, 0.331994]` | 40.0% |
| 600 | `Cloned-HMM (c=4)` | 20 | 2376.0 | 4.10 | 84.22% | `0.237996 [0.212906, 0.269254]` | 73.3% |
| 600 | `Cloned-HMM (c=5)` | 10 | 1349.1 | 2.35 | 88.56% | `0.200491 [0.187934, 0.219254]` | 93.3% |
| 600 | `Cloned-HMM (c=6)` | 10 | 1409.0 | 2.47 | **90.00%** | **`0.187982 [0.187822, 0.188151]`** | **100.0%** |
| 600 | `Cloned-HMM (c=8)` | 10 | 1499.2 | 2.68 | **90.00%** | **`0.187978 [0.187819, 0.188149]`** | **100.0%** |
| 5000 | `Empirical-Freq(Q_emp)` | — | 0.0 | 0.00 | **90.00%** | `0.186815 [0.186786, 0.186845]` | 100.0% |
| 5000 | `Cloned-HMM (c=4)` | 1 | 91.5 | 0.16 | 64.00% | `0.416957 [0.379453, 0.453150]` | 6.7% |
| 5000 | `Cloned-HMM (c=4)` | 10 | 891.7 | 1.58 | 75.56% | `0.312022 [0.280706, 0.343319]` | 33.3% |
| 5000 | `Cloned-HMM (c=4)` | 20 | 1826.3 | 3.24 | 80.61% | `0.268190 [0.236881, 0.299525]` | 56.7% |
| 5000 | `Cloned-HMM (c=5)` | 10 | 918.3 | 1.65 | **90.00%** | **`0.186815 [0.186786, 0.186845]`** | **100.0%** |
| 5000 | `Cloned-HMM (c=6)` | 10 | 882.3 | 1.60 | **90.00%** | **`0.186815 [0.186786, 0.186845]`** | **100.0%** |
| 5000 | `Cloned-HMM (c=8)` | 10 | 813.5 | 1.49 | **90.00%** | **`0.186815 [0.186786, 0.186845]`** | **100.0%** |

**Paper Main-Text Recommendation:** Use this **30-seed unified reference table (`R=10, max_iter=150, tol=1e-7`)** as the single canonical source for the main text (`c=4: 77.00%, BS=0.3006`; `c=6: 90.00%, BS=0.1880`; `c=8: 90.00%, BS=0.1880` at `N=600`), and explicitly label any `R=1` or `R=20` sensitivity rows with their exact restart budget.

---

## 4. Three-Way Equal-Compute Budget Audit (`B=4, L=4, c=4, N=600, 30 Seeds`)

In Round 1, `1×1500` early-stopped at `~433` actual iterations while `10×150` ran `~1490` iterations, making "equal iteration cap" unequal in actual work. Below we strictly separate all three compute definitions:

| Compute Control Type | Configuration | Actual EM Iters | Wall Time (s) | Pop Top-1 (%) | Pop Brier (95% CI) | Success (`>=85%`) |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: |
| **1. Equal Max-Iter Cap** (`tol=1e-8`) | `1×1500` (early stop) | 431.0 | 0.74 | 67.61% | `0.382239 [0.350913, 0.413697]` | 10.0% |
| **1. Equal Max-Iter Cap** (`tol=1e-8`) | `10×150` (early stop) | 1490.4 | 2.57 | **77.00%** | `0.300527 [0.269133, 0.331898]` | **40.0%** |
| **2. Equal ACTUAL EM Iters** (`tol=0`) | `1×1500` (no early stop) | **1500.0** | **2.57** | 67.61% | `0.382183 [0.350789, 0.413660]` | 10.0% |
| **2. Equal ACTUAL EM Iters** (`tol=0`) | `3×500` (no early stop) | **1500.0** | **2.59** | 74.83% | `0.319500 [0.288099, 0.350630]` | 30.0% |
| **2. Equal ACTUAL EM Iters** (`tol=0`) | `5×300` (no early stop) | **1500.0** | **2.62** | **77.00%** | `0.300754 [0.269359, 0.332096]` | **40.0%** |
| **2. Equal ACTUAL EM Iters** (`tol=0`) | `10×150` (no early stop) | **1500.0** | **2.61** | 71.22% | `0.350790 [0.325738, 0.369684]` | 13.3% |
| **3. Equal Wall-Clock** (`0.5s` cap) | `single_run_wall0.5s` (`R=1`) | 335.0 | 0.56 | 66.89% | `0.387780 [0.357770, 0.417767]` | 6.7% |
| **3. Equal Wall-Clock** (`0.5s` cap) | `multi_restart_wall0.5s` (`R=3`) | 355.4 | 0.62 | **71.22%** | `0.350991 [0.319674, 0.376096]` | **16.7%** |

**Takeaway:** Turning off early stopping (`tol=0`, exact `1500` actual iterations and `~2.6s` wall-clock for all arms) confirms that **running a single restart for 1500 iterations gains `0.00 pp` over stopping at 431 iterations (`67.61%` vs `67.61%`)** because EM is trapped in a stationary local optimum. Splitting the exact same 1500 actual iterations into `5×300` improves success from `10.0%` to `40.0%` (`77.00%` acc), while overly short runs (`10×150` on a harder init block) can under-converge (`71.22%`). Under equal `0.5s` wall-clock budget, `R=3` restarts still beats `R=1` (`71.22%` vs `66.89%`). However, **mild over-parameterization (`c=6` or `c=8`) is far more effective than simply adding restarts at `c=4`** (`100%` success at `R=10` in the exact same `~1.5–2.6s`).
