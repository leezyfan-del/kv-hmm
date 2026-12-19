# Final Scientific Assessment (Audit v2 — ICML / NeurIPS Readiness)

## 1. Overall Verdict

After completing the Round-2 audit (`audit_v2`), the paper's core scientific thesis — **history-aware latent-state modeling (`Cloned HMM with Online Dwell-Time Adaptation`) resolves role aliasing to predict multi-step first-reuse distributions and guide concurrent KV-cache management** — is **mathematically sound, empirically reproducible, and publishable at a top venue**, PROVIDED the manuscript adopts the six scope/rigor corrections established in this audit.

---

## 2. Classification of Claims: Proven Theorems vs. Empirical Findings vs. Retracted/Downgraded Claims

### A. Strictly Proven Mathematical Theorems (Ready for Main-Text Propositions)
1. **Proposition 1 (Fixed-Window Memory Limit):** Under deterministic shared corridors (Condition A) or stochastic corridors satisfying $O_{1:L} \perp B$ and $Y \perp O_{1:L} \mid B$ (Condition B), $I(Y; W_k) = 0$ for all $L \ge k$, giving $A_k^* = \max_y P(Y=y)$ and $\mathrm{BS}_k^* = 1 - \sum_y P(Y=y)^2$.
2. **Proposition 2 (Nonnegative Rank Lower Bound & Strict Separation):** Under deterministic hard emissions and linear clone readout, $\mathrm{rank}(\widehat{Q}) \le \mathrm{rank}_+(\widehat{Q}) \le c$. For $Q_{\text{ns}} = (I_4 + C_4)/2$, combinatorial bipartite 8-cycle covering proves $\mathrm{rank}(Q_{\text{ns}}) = 3 < \mathrm{rank}_+(Q_{\text{ns}}) = 4$ (no NMF heuristic needed).
3. **Proposition 3 (Tight Brier Risk Lower Bound for $c < B$):** Under uniform entry and symmetric $Q = \rho I_B + (1-\rho)U_B$, $R(\widehat{Q}) \ge R_{\text{Bayes}} + \frac{\max(B-c, 0)}{B}\rho^2$, strictly achieved by **any** non-empty partition of $B$ branches into $c$ clones.
4. **Proposition 4 (Exact Finite-Sample Brier Risk of Unsmoothed $Q_{\text{emp}}$):** $R_{\text{freq}}(N) = R_{\text{Bayes}} + R_{\text{Bayes}}\sum_{k=1}^N P(K=k)/k + (1 - 1/B - R_{\text{Bayes}})P(K=0)$, with 2nd-order expansion $R_{\text{Bayes}}(1 + B/N + B(B-1)/N^2 + O(B^3/N^3))$, validated to $|z| \le 2.09$ over 100,000 Monte Carlo trials.
5. **Exact Bayesian Filtering & First-Hitting Recursion:** $O(c^2)$ block filtering and $F_h = T(E + (1-E)\odot F_{h-1})$ ($O(H S^2 |\mathcal{A}|)$ dense all-target precomputation) match analytical truth to `< 1e-12`.
6. **Static Top-$K$ Discounted First-Reuse Utility Maximization:** $V(a) = \sum_w P_w(\Delta_{w,a} \le L_w)$ maximizes static equal-size expected discounted first-reuse utility with truncation bound $0 \le V_\infty(a) - V_H(a) \le W\gamma^H$.

### B. Rigorously Supported Empirical Findings (Must Remain Stated as Empirical, Not Theorems)
1. **EM Clone-Collision Bottleneck at $c = B$ & Over-Parameterization Relief ($c > B$):** At $B=4, L=4, R=10$, `c=4` gets trapped in clone-collision local optima (`68%` failure at $N=600, 5000$; `full_MAP_gap = +99.7` to `+836.9` nats), whereas `c=6, 8` achieves `100%` near-MLE recovery (`||Q_EM - Q_emp||_F <= 3e-4`) and matches empirical-frequency finite-sample scaling (`|R(Q_EM) - R(Q_emp)| <= 4e-6` at $N \ge 600$).
2. **Equal-Actual-Compute Restart Advantage at $c=4$:** With early stopping disabled (`tol=0`, exact `1500` iterations), `5×300` (`77.0%`, `40%` success) clearly outperforms `1×1500` (`67.6%`, `10%` success).
3. **Suffix-Backoff Extrapolation Failure of $n$-gram Models:** `Markov-9` and `VOM(9)` fail on `L=5,6,8` (`24.9%`) because `100%` of test contexts are unseen and suffix backoff strips `Planner_b` down to `(S,S,S,S)` (`eff_order = 4.00`, `retain_branch = 0.0%`).
4. **Odd-to-Even Parity Oscillator Failure Mode:** On `B_interpolation`, `5/5` audited `c=4` models learn bipartite period-2 eigenvalues (`±0.78`), collapsing unseen even-step exit predictions to `16.3%` (`BS = 1.112`).
5. **Concurrent Multi-Workflow Cache Benefit:** On synthetic equal-slot replay, history-aware prediction adds `0.00 pp` at `W=1` (where `Markov-1` already solves eviction) but unlocks **`+2.3 to +3.1 pp` hit rate (`~11%` miss reduction vs `Markov-1`)** at `W = 4..32` concurrency.
6. **Augmented-State `(s, d)` Dwell Consistency:** Replacing runtime post-hoc step-1 override with self-consistent `(s, d)` rollout cuts non-geometric multi-step first-hitting CDF MAE by **3×–5×** (`0.17–0.19 -> 0.05–0.09`).
7. **Real 1× A800 80GB SGLang End-to-End Speedups (Model A):** Verified `1.215×` (`fig5-llama-1024-c64`), `1.318×` (`nat-peer-qwen3-c32`), and `1.033×` (`nat-qwen3-b4-4096-64`, `p=2.7e-7`) over `kvflow-repaired-std`, plus beating `hicache-lru` and `markov1-std` on aliased workloads (`108.19s` vs `111.32s` vs `115.58s`).

### C. Claims Deleted, Repaired, or Downgraded from Round 1
| Round-1 Claim | Action Taken in Audit v2 |
| :--- | :--- |
| Model called `Cloned HSMM` | **RENAMED** to `Cloned HMM with Online Dwell-Time Adaptation` |
| "$V(a)$ is a probabilistic Belady MIN optimality theorem" | **DELETED**; replaced by static equal-size Top-$K$ expected discounted first-reuse theorem |
| "$\hat{p} \to 0.3 p_0 + 0.7 p_{\text{true}}$ under fixed $\lambda=0.98$" | **DELETED**; replaced by stationary distribution mean `0.30693 p0 + 0.69307 p_true`, SD `0.0279`, half-life `34.3` obs |
| "NMF error `0.4106` proves $\mathrm{rank}_+(Q_{\text{ns}})=4$" | **REPLACED** by exact combinatorial bipartite 8-cycle proof |
| "$O_{1:L} \perp B$ implies $I(Y; W_k) = 0$" | **REPAIRED** with explicit Condition A (deterministic corridor) or Condition B ($Y \perp O_{1:L} \mid B$) |
| "`c=5,6,8` at `N=5000` within `< 1e-4` of Bayes bound" | **CORRECTED** to `1.61e-4` (25 seeds) / `1.79e-4` (Round-1 10 seeds), explained by Prop 4 (`1.49e-4`) |
| "Entry at `L=4, H=4` reduces CDF Brier by `56.7%`" | **RELABELED**: `post_Bi (t=0)` has `Delta_Y = 5 > 4` (`0%` reduction at `H=4`, `58.7%–75.0%` at `H >= 5`); Round-1 `"entry"` was `post_S1 (t=1)` (`Delta_Y = 4`) |
| "Precomputation complexity is $O(H S^2)$" | **CORRECTED** to $O(H S^2 |\mathcal{A}|)$ for all $|\mathcal{A}|$ targets simultaneously |
| "$R(Q_{\text{EM}}) - R(Q_{\text{emp}})$ is non-negative optimization gap" | **REPAIRED**: exact cross-term identity shows negative values on `60%–88%` of `c=6,8` seeds; use training KL/MAP gaps instead |
| "Single-stream replay shows `+1.4 pp` Cloned-HMM gain over `Markov-1` at `K=6`" | **CORRECTED**: clean episode clearing gives `0.00 pp` at `W=1`; history-aware cache gain (`+2.3–3.1 pp`) requires `W >= 4` concurrency |

---

## 3. Most Critical Remaining Gaps for Camera-Ready / Rebuttal
1. **Deploy & Benchmark Model C on Real A800 SGLang:** Re-running `nat-qwen3-b4-4096-64` and `fig5-llama-1024-c64` on 1× A800 80GB with Model C (`Dirichlet(1.0)`, `R=10`, `c > B`, optional `<EOS>` absorbing state and augmented `(s, d)` dwell rollout) would close the remaining Model A vs. Model C gap on real hardware.
2. **Archive Missing `fig5-qwen` 32B `model.json` Provenance:** Commit the exact `model.json` files for `fig5-qwen-1024-c10` and `fig5-qwen-512-c20` so their clone count is 100% git-verifiable.
3. **Real Multi-Agent Production Traces Beyond Synthetic Corridors:** Adding 1–2 open-source real-world multi-agent traces (e.g., SWE-agent / AutoGen / LangGraph tool-calling logs with variable-length multi-tool loops) will further strengthen external validity beyond controlled synthetic corridors and FinQA/PEER benchmarks.
