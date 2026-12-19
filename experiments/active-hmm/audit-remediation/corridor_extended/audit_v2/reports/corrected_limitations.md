# Corrected Limitations & Scope Boundaries

This document replaces Round-1 `reports/limitations.md` with strict precision across all five Round-2 audit findings and Proposition 4.

1. **Non-Convex EM Local Optima & Clone Collision at Exact Boundary Capacity ($c = B$):**
   - Although $c = B = 4$ clones suffice in theory for any fixed corridor length $L$ (Propositions 2–3), Baum-Welch EM at $c = 4$ exhibits severe clone collision (`min_pair_post_l1 ≈ 0.015`, effective rank `2.99`, full-trajectory MAP gap `+99.7` to `+836.9` nats) on `~60–68%` of independent datasets under `R = 10` Dirichlet restarts — **even at $N_{\text{train}} = 5000$** (`75.56%` accuracy, `BS = 0.3120`, `33.3%` recovery).
   - Mild over-parameterization (`c = 6` or `c = 8` for $B = 4$) resolves fixed-$L$ optimization completely (`100%` near-MLE recovery at $N \ge 600$, matching $Q_{\text{emp}}$ to `< 4e-6`), **but introduces a trade-off on repeated-tool length extrapolation**, where `c = 8` drops from `90.2%` (`c = 4`) to `79.6%` by memorizing finite training lengths as step counters.

2. **Runtime vs. Paper Model Discrepancy (Model A vs. Model C):**
   - All prior 1× A800 80GB SGLang end-to-end benchmarks (`PAPER_STATS_SUMMARY.md`, `EXTRA_BASELINES_REPORT.md`, `ABLATION_REPORT.md`) were executed with **Model A**: `AgentDistanceHMM.fit` using deterministic `predecessor_det` initialization, `R = 1`, `iterations = 25`, `smoothing = 0.1`, `c in {1, 2, 4}` selected by validation LL, and **post-hoc step-1 dwell-time overriding** in `AgentReusePlanner._apply_hsmm_and_online`.
   - None of the prior A800 numbers used Dirichlet multi-restart or `c = 6/8` over-parameterization. Furthermore, `fig5-qwen` 32B `model.json` files were not committed to git (marked `unverified` for exact clone count).
   - Because the runtime applies post-hoc step-1 dwell overrides on top of a static precomputed first-hitting table (causing `0.17–0.19` CDF MAE vs `0.05–0.09` for a self-consistent augmented-state `(s, d)` model), the deployed system **must be named `Cloned HMM with Online Dwell-Time Adaptation`**, NOT strict `Cloned HSMM`.

3. **Fixed-$\lambda = 0.98$ Online Dwell Shrinkage Does Not Asymptotically Converge:**
   - Under `SOJOURN_DECAY = 0.98`, effective sample size saturates at $N_\infty = 50$. The estimator $\hat{p}_t$ converges in distribution to a stationary random variable (mean $0.30693 p_0 + 0.69307 p_{\text{true}}$, persistent SD $0.06965\sqrt{p_{\text{true}}(1-p_{\text{true}})}$) rather than a deterministic constant. This deliberately trades asymptotic consistency for `34.3`-observation half-life drift adaptation.

4. **Strong Fair Baselines Match or Beat Cloned HMM on Clean Synthetic Sub-Regimes:**
   - **Fixed known $L$:** Sparse `Markov-(L+1)` and `VOM(max=9)` match `Cloned-HMM` in exit accuracy (`90.0%`), memory footprint (even smaller on sparse distinct-tool trees), and synthetic concurrent cache hit rate (`75.5%–76.2%`).
   - **Single-symbol repeated corridors:** `RLE-Markov(no_count)`, `Last-Distinct-Role`, and `Last-NonShared-Rule` match `Cloned-HMM(c=4)` on extrapolation (`90.2%`, `BS = 0.185`) and **dramatically beat** `Cloned-HMM` on odd-to-even interpolation (`89.9%` vs `24.0%`), where Cloned HMM learns bipartite period-2 parity clones ($\pm \lambda$ eigenvalues of $T_{SS}$). Cloned HMM's distinct advantage emerges when corridors combine **multiple distinct shared tools, unknown variable lengths, and unlabeled role graphs** where neither fixed-$k$ suffix backoff nor single-symbol RLE suffices.

5. **Synthetic Replay Scope vs. Real End-to-End GPU Serving:**
   - On single-stream (`W = 1`) synthetic equal-slot replay, `Markov-1` already achieves `60.08%` (`L=4, K=6`) and `70.39%` (`L=4, K=8`), leaving **0.00 pp** additional request hit rate for `Cloned-HMM` (the `+2.3–3.1 pp` history-aware cache benefit emerges only under **multi-workflow concurrency `W >= 4`**).
   - Multi-workflow utility $V(a)$ is proven optimal only for **static equal-size Top-$K$ expected discounted first-reuse selection**, NOT as a general dynamic probabilistic Belady MIN theorem.
   - Right-censored HMM training without an explicit `<EOS>` absorbing state leaves terminal `Summary` rows uniform (`1/S`), causing slight post-termination CDF drift (`0.0470 -> 0.0613`) when horizon $H$ exceeds remaining episode length.

6. **Scope of Proposition 4:**
   - Proposition 4 gives the exact finite-sample expected Brier risk of the **unsmoothed empirical frequency estimator $Q_{\text{emp}}$**; it is NOT an information-theoretic minimax lower bound (regularized/shrunk estimators — including `Cloned-HMM(c=8)` with `0.05/S` smoothing at $N=40, 60$ — achieve slightly lower population Brier than $Q_{\text{emp}}$ via negative algebraic cross-term shrinkage).
