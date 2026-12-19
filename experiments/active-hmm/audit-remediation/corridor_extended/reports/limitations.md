# Limitations, Negative Results, and Open Reviewer Questions

In accordance with rigorous scientific reporting standards, this document explicitly records every negative result, theoretical boundary, and unresolved limitation observed in the extended shared-corridor study.

---

## 1. Optimization Gap of Baum–Welch EM at Exact Rank Capacity ($c = B$) and Deep Corridors ($L \ge 4$)

- **Observed Negative Result**: Although Proposition 2 & 3 prove that $c = B = 4$ clones suffice to achieve the exact Bayes-optimal Brier score (`0.1867`) at arbitrary corridor length $L$, actual Baum–Welch EM trained at the tight boundary $c = 4$ degrades monotonically as $L$ grows (`L=1: 90.0%`, `L=2: 90.0%`, `L=3: 89.3%`, `L=4: 77.0%`, `L=6: 61.1%`, `L=8: 35.1%` under `dirichlet_1.0`, $R=10$, $N_{\text{train}}=600$).
- **Root Cause**: This is an **optimization bottleneck**, not a sample-size or representation limit: increasing $N_{\text{train}}$ by $83\times$ (`60 → 5000`) at $c=4, L=4$ still leaves EM stuck at `0.2750` Brier (`BS_Bayes = 0.1867`).
- **Practical Mitigation & Remaining Limit**: Mild clone over-parameterization ($c = 5, 6, 8 > B$) eliminates the $L=4$ optimization gap completely (`c=6` achieves `90.00%` Top-1 and `0.1868` Brier at $N=5000$, `0.1879` at $N=600$, with zero overfitting). However, at very deep corridors ($L = 8$) under diffuse `dirichlet_1.0` initialization and 180 iterations, mutual information $I(B; Z_8)$ still decays (`0.335` bits at `c=4, R=10`), indicating that propagating EM credit across 8+ completely identical shared roles remains an open optimization challenge without curriculum/spectral initialization or Viterbi-style hard EM.

## 2. Deterministic Predecessor Initialization Fails Completely on $L \ge 2$ Corridors

- **Observed Negative Result**: The original runtime initializer in `agent_policy.py` (`predecessor_det`) achieves `1.999` bits of mutual information at $\ell = 1$ (`SharedTool_1`), then instantaneously collapses to **`0.000` bits** at $\ell = 2 \dots L$ (`25.0%` exit Top-1, `0.751` Brier) because inner corridor tools have only one immediate predecessor. Even adding small random jitter (`predecessor_jitter`) fails (`25.0%`), showing that the clone-0 basin is strongly attracting.
- **Note on Terminology**: We describe this empirically as **symmetry-induced degeneracy / initialization failure**, avoiding unverified claims of a strict EM saddle point (since we did not compute Hessian eigenvalues).
- **Implication for Runtime Code**: If deploying `agent_policy.py` on workflows with $L \ge 2$ consecutive shared roles, `AgentDistanceHMM.fit()` should be upgraded from deterministic predecessor assignment to multi-restart `dirichlet_1.0` initialization with mild clone over-parameterization ($c \ge B + 2$).

## 3. Sparse High-Order Markov, VOM, and Simple Rules Solve Fixed-Length Corridors Competitively

- **Honest Finding**: On fixed-length synthetic corridors where $L$ is bounded and known (or covered by $k_{\max}=9$), **sparse `Markov-(L+1)`**, **`VOM(max=9)`**, and **`Last-NonShared-Rule`** all achieve **exact Bayes-optimal `90.00%` exit Top-1** across all $L \in \{1,2,3,4,6,8\}$.
- **Real Memory & Speed Reality**: Contrary to nominal dense bounds ($|\mathcal{A}|^k$ vs $c|\mathcal{A}|$), **sparse `VOM(max=9)` and sparse `Markov-5` are actually smaller and faster for single-step lookup on these low-branching DAGs** than dense-matrix `Cloned HMM (c=4)`:
  - At $L=4, |\mathcal{A}|=16$: sparse `VOM(max=9)` uses `26.1 KB` (`66` contexts) vs dense `Cloned HMM (c=4)` `36.4 KB` (`33.3 KB` NumPy + `3.1 KB` Python).
  - At multi-tenant $|\mathcal{A}|=192, L=4$: sparse `VOM(max=9)` uses `240 KB` vs dense `Cloned HMM (c=4)` **`4.76 MB`** (`590,592` dense float64 entries, most near zero!).
  - Single-step update + prediction latency (`p50`): sparse `VOM(max=9)` `~6.1 µs` vs dense `Cloned HMM (c=4)` `~8.4–12.3 µs` (both negligible relative to ~1 s LLM requests).
- **Where Cloned HMM Truly Wins (and Where It Does Not)**:
  - **Wins decisively on**: (i) **length extrapolation** on repeated shared roles (`C_extrapolation`: `Cloned HMM 86.3%` vs `Markov-9 / VOM 25.4%`); (ii) **exact polynomial-time multi-step first-hitting tables** $F_h$ (where smoothed high-order Markov-$k$ suffers exponential $k$-gram expansion at $k=9, H=16$); and (iii) **constant $O(c)$ per-workflow belief state** without hard-coding a "shared role" heuristic (`Last-NonShared-Rule` breaks whenever a shared role legitimately modifies branch state).
  - **Needs future engineering**: Storing Cloned HMM's transition matrix as **sparse role-to-role $c \times c$ blocks** rather than a dense $(c|\mathcal{A}|)^2$ array would cut multi-tenant memory by $>50\times$ while preserving $O(c^2)$ filtering.

## 4. Failure on Odd-to-Even Length Interpolation (`B_interpolation`) & OOV Extrapolation (`distinct_tools`)

- **Odd-to-Even Interpolation (`repeated_tool`, Train $L \in \{1,3,5,7\}$, Test $L \in \{2,4,6\}$)**: `Cloned HMM (c=4)` drops to **`19.9%`** (and `c=8` to `31.8%`), while `Markov-1..9` and `VOM` drop to `25.1%`. Because training only ever exits after odd steps, EM learns clone transitions that cycle with odd parity, inverting or misrouting exits at unseen even lengths. Only `Last-NonShared-Rule` (`89.8%`) succeeds by hard-coding domain invariance.
- **OOV & Unseen Exit Edges (`distinct_tools`)**: When `SharedTool_1..L` uses position-specific IDs, `B_interpolation` has `0%` seen exit edges and `C_extrapolation` has `24.9%` OOV roles; all statistical models drop to `25%`. This is a structural support/OOV limitation rather than a memory failure and must not be conflated with history forgetting.

## 5. Model Naming & Online Dwell-Time Table Consistency

- **Not a Strict Explicit-Duration HSMM**: Auditing `agent_policy.py` confirms that `AgentDistanceHMM` is a **Cloned HMM** (not an augmented-state explicit-duration HSMM as in Yu 2010), paired with a post-hoc online dwell-time hazard and exponential-decay transition correction in `AgentReusePlanner._apply_hsmm_and_online`.
- **Quantified Multi-Step Inconsistency (`results/online_dwell_consistency.json`)**: Because online dwell adaptation modifies step-1 probabilities `cdf[0]` while keeping the precomputed static multi-step table `cdf[1:]` (only enforcing monotonicity via `max(cdf[1:], next_vec)`), a non-geometric 3-step self-loop workload produces an exact $h=2$ CDF discrepancy of **`0.138`** (at sojourn $d=1$) and **`0.080`** (at sojourn $d=3$). In addition, the outer shrinkage weight $\alpha = \min(0.7, N/(N+8))$ and fixed exponential decay $\lambda=0.98$ (effective sample cap $50$) prevent asymptotic convergence to the exact true hazard ($\hat{p} \to 0.3 p_0 + 0.7 p_{\text{true}}$); it should therefore be described strictly as **variance-controlled online adaptation**, not a consistent estimator.

## 6. Synthetic Replay vs. Real End-to-End SGLang Serving

- The equal-size single-stream KV-cache replay in `eval_first_hitting.py` is explicitly a **synthetic microbenchmark** isolating how multi-step first-hitting accuracy affects hit rate under Belady MIN's classical assumptions. It is **not** a substitute for real SGLang end-to-end serving (which is separately evaluated on 1× A800 80GB across 8B and 32B models in `../PAPER_STATS_SUMMARY.md`).
