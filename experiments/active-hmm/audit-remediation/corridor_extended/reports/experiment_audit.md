# Audit of Original Shared-Corridor Experiment (`eval_corridor_stress.py`)

This report audits the original shared-corridor stress test at `experiments/active-hmm/audit-remediation/eval_corridor_stress.py` and its runtime counterpart `sglang/srt/hmm_shadow/agent_policy.py`, reproduces its exact outputs, and identifies methodological flaws corrected in `corridor_extended/`.

## 1. Exact Reproduction of Original Script

Re-running `python3 experiments/active-hmm/audit-remediation/eval_corridor_stress.py` bit-for-bit reproduces `corridor_stress_test.md` and `corridor_stress_test.json`:

| Corridor Length $L$ | $\|\mathcal{A}\|$ | Markov-1 Exit Acc (Brier) | Markov-2 Exit Acc (Brier) | Markov-3 Exit Acc (Brier) | Cloned HMM ($c=4$) Exit Acc (Brier) |
| :---: | ---: | ---: | ---: | ---: | ---: |
| `L=1` | 13 | 30.0% (0.752) | 92.5% (0.142) | 92.5% (0.142) | 92.5% (0.142) |
| `L=2` | 14 | 17.5% (0.765) | 17.5% (0.765) | 90.0% (0.180) | 90.0% (0.180) |
| `L=3` | 15 | 32.5% (0.764) | 32.5% (0.764) | 32.5% (0.764) | 90.0% (0.196) |
| `L=4` | 16 | 30.0% (0.744) | 30.0% (0.744) | 30.0% (0.744) | 70.0% (0.277) |

## 2. Ten-Point Code & Protocol Audit

1. **Data Generation, Branch Prior, Noise Model, and Split Sizes**:
   - Uniform entry over 4 branches (`b = rng.randrange(4)`).
   - **Asymmetric 1-neighbor noise**: `exit_b = b` with prob `0.95`, else `(b + 1) % 4` with prob `0.05` (not uniform across $j \neq b$).
   - Very small splits: $N_{\text{train}} = 60$, $N_{\text{test}} = 40$ (binomial SE at $p=0.25$ is $\sqrt{0.25\times 0.75/40} = 6.85\%$, causing massive single-seed test noise).
2. **Trajectory-Level Splitting**:
   - Confirmed: `train` and `test` are sampled as independent complete workflow trajectories (`[Planner_b, SharedTool_1..L, Analyst_y, Summary_y]`).
3. **Lack of Pairing Across $L$ (Why Markov-1 Varied 30%, 17.5%, 32.5%, 30%)**:
   - **Root cause found at line 38**: `rng = random.Random(seed + corridor_len * 37)`. Each $L$ used a **different random seed** (`2062, 2099, 2136, 2173`), producing completely unpaired entry/exit samples across $L$. Combined with $N_{\text{test}}=40$, predicting the empirical majority branch from 60 training samples yielded `12/40=30.0%`, `7/40=17.5%`, `13/40=32.5%`, and `12/40=30.0%`. Under our paired Protocol B ($N_{\text{test}}=1000$ + exact population expectation), Markov-1 is **exactly `25.00%`** across every $L \in \{1, 2, 3, 4, 6, 8\}$.
4. **Markov-$k$ Window Definition**:
   - Confirmed: uses the most recent $k$ observable roles `tuple(seq[i - order + 1 : i + 1])` with backoff to lower orders if unseen, **zero smoothing** (raw MLE), and **no `<BOS>` padding**.
5. **Strict Online Forward Filtering in Cloned HMM**:
   - Confirmed: test inference calls `post = model.update(post, seq[i])` sequentially and predicts from `post @ model.transition`. Zero backward pass, Viterbi smoothing, or future lookahead occurs during testing.
6. **Data Leakage Check**:
   - Minor protocol flaw at line 52: `agents = sorted({a for s in train + test for a in s})` constructs the vocabulary from `train + test`. While benign when train and test share the same fixed role set, `corridor_extended/` strictly constructs `train_vocab` from `train` only and explicitly measures OOV rates in cross-length extrapolation.
7. **Brier Score Definition & Normalization**:
   - Confirmed: multiclass sum of squared errors over all $|\mathcal{A}|$ classes, averaged over steps: $\frac{1}{N}\sum_n \sum_{a \in \mathcal{A}} (\hat{p}_a - \mathbb{I}[a=y_n])^2$. Both Markov-$k$ and Cloned HMM probability vectors sum to $1.0$.
8. **Dirichlet Initialization, EM Updates, Pseudocount, Stopping, and Restart Selection**:
   - Row-wise `rng.dirichlet(np.ones(size))` (symmetric Dirichlet(1.0)), fixed `iterations=80`, `restarts=8`, fixed `seed=42`.
   - M-step adds additive pseudocount `smoothing / size` (`0.05 / size`), which corresponds to weak MAP-EM regularization, **distinct from** the Dirichlet(1.0) random initialization.
   - **Subtle bug found at lines 137–144**: restart selection summed $\sum_{t=1}^{T-1} \log P(O_t \mid O_{<t})$, omitting the $t=0$ term $\log P(O_0)$. Fixed in `corridor_extended/scripts/corridor_core.py` to evaluate exact full sequence log-likelihood $\sum_{t=0}^{T-1} \log P(O_t \mid O_{<t})$.
9. **Differences vs Runtime `agent_policy.py`**:
   - Runtime `AgentDistanceHMM.fit()` uses **deterministic 1-step predecessor clone assignment** (`assignment[cur][prev]`), default `clones=2, iterations=20, smoothing=0.1`. On $L \ge 2$ corridors, every inner role `SharedTool_l` ($l \ge 2$) has only **one** immediate predecessor (`SharedTool_{l-1}`), so deterministic initialization maps 100% of trajectories to clone 0 while clones $1 \dots c-1$ start identically uniform, causing **symmetry-induced degeneracy** in Baum-Welch EM.
   - Runtime `AgentReusePlanner` additionally applies post-hoc online dwell-time hazard and transition adaptation (`_apply_hsmm_and_online`) to step-1 probabilities, whereas `eval_corridor_stress.py` evaluates pure static `AgentDistanceHMM`.
10. **State Space Reporting Flaw**:
    - `corridor_stress_test.md` reported `len(agents)**k` vs `len(agents)*clones`. These are **nominal dense upper bounds**, NOT actual sparse observed contexts or allocated memory. In reality, sparse Markov-$k$ only stores observed contexts (`90` contexts at $L=4, k=5$, `31.6 KB`), whereas dense Cloned HMM allocates a full $(c|\mathcal{A}|)^2$ matrix (`4,160` params, `33.3 KB` NumPy buffer at $|\mathcal{A}|=16$; `4.72 MB` at $|\mathcal{A}|=192$). All real memory metrics are separated and benchmarked honestly in `results/runtime_benchmark.csv`.
