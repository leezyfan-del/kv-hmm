# Corrected Theoretical Analysis (Propositions 1–4 + Fixed-$\lambda$ & Complexity Corrections)

This document supersedes Round-1 `reports/theoretical_analysis.md` by repairing every logical gap identified in the Round-2 audit (Section X) and adding **Proposition 4** (exact finite-sample empirical-frequency Brier risk).

---

## Proposition 1 (Fixed-Window Memory Limit — Repaired Sufficiency Conditions)

> **Why Round-1 Needed Repair:** In Round 1, stating only $O_{1:L} \perp B$ does NOT imply $I(Y; W_k) = 0$ (counterexample: $B, W \stackrel{\text{i.i.d.}}{\sim} \mathrm{Bernoulli}(1/2)$ and $Y = W$ satisfies $W \perp B$ yet $I(Y; W) = 1$ bit!).

**Proposition 1 (Corrected):** Consider a corridor episode $B \to O_1 \to \dots \to O_L \to Y$ with fixed length $L \ge k$, where a $k$-th order predictor observes only the $k$-step suffix $W_k = (O_{L-k+1}, \dots, O_L)$. Suppose **either** of the following sufficient conditions holds:
- **(Condition A — Deterministic Shared Corridor):** For every branch $b \in \{1,\dots,B\}$, the corridor sequence $O_{1:L} = (s_1,\dots,s_L)$ is identical and deterministic.
- **(Condition B — Conditional Independence in Stochastic Corridors):** $O_{1:L} \perp B$ **and** $Y \perp O_{1:L} \mid B$.

Then $I(Y; W_k) = 0$ (and $I(B; W_k) = 0$). Consequently, **any** predictor $\hat{p}(W_k)$ that depends only on $W_k$ is bounded below in Bayes-optimal accuracy and multiclass Brier score by:
$$
A_k^* = \max_y P(Y = y), \qquad \mathrm{BS}_k^* = 1 - \sum_{y=1}^B P(Y=y)^2.
$$
For $B = 4$ uniform exits, $A_k^* = 0.25$ and $\mathrm{BS}_k^* = 0.75$.

**Proof:**
- Under Condition A, $W_k$ is a constant random variable, hence independent of $(B, Y)$, so $P(Y=y \mid W_k) = P(Y=y)$ and $I(Y; W_k) = 0$.
- Under Condition B, for any $y, w$,
  $$
  P(Y=y, O_{1:L}=w) = \sum_b P(B=b) P(O_{1:L}=w \mid B=b) P(Y=y \mid B=b, O_{1:L}=w) = P(O_{1:L}=w) \sum_b P(B=b) P(Y=y \mid B=b) = P(O_{1:L}=w) P(Y=y).
  $$
  Thus $Y \perp O_{1:L}$, and since $W_k$ is a measurable function of $O_{1:L}$, $Y \perp W_k$ and $I(Y; W_k) = 0$.
- For any predictor $\hat{p}(W_k)$, $\mathbb{E}[\mathbf{1}_{\arg\max \hat{p} = Y} \mid W_k] \le \max_y P(Y=y \mid W_k) = \max_y P(Y=y)$, and because multiclass Brier is a strictly proper scoring rule, $\mathbb{E}[\mathrm{BS}(\hat{p}(W_k))] = 1 - \sum_y P(Y=y)^2 + \mathbb{E}[\|\hat{p}(W_k) - P(Y)\|_2^2] \ge 1 - \sum_y P(Y=y)^2$. $\blacksquare$

---

## Proposition 2 (Nonnegative Rank Lower Bound — Combinatorial Proof Replacing NMF Residual)

> **Why Round-1 Needed Repair:** Reporting a nonzero NMF residual (`0.4106`) on $Q_{\text{ns}} = (I_4 + C_4)/2$ is numerical evidence, NOT a proof that $\mathrm{rank}_+(Q_{\text{ns}}) = 4$.

**Proposition 2 (Corrected):** Assume deterministic hard emissions ($E_{s,a} = \mathbf{1}[s \in \mathcal{S}_a]$ with $|\mathcal{S}_a| = c$), linear probabilistic exit readout from the final shared role's $c$ clones, and that all entry information reaches the exit solely through the clone posterior vector $m_i \in \Delta^c$ at position $L$. Then the induced entry-to-exit conditional probability matrix $\widehat{Q} \in \mathbb{R}_{\ge 0}^{B \times B}$ factorizes as $\widehat{Q} = M D$ with row-stochastic $M \in \mathbb{R}_{\ge 0}^{B \times c}$ and $D \in \mathbb{R}_{\ge 0}^{c \times B}$, hence:
$$
\mathrm{rank}(\widehat{Q}) \le \mathrm{rank}_+(\widehat{Q}) \le c.
$$
In particular:
1. If $\mathrm{rank}(Q) = B$, exact realization requires $c \ge B$.
2. **Strict Separation Between Ordinary Rank and Nonnegative Rank (Combinatorial Proof):** For the $4 \times 4$ doubly-stochastic matrix $Q_{\text{ns}} = \frac{1}{2}(I_4 + C_4)$ (where $C_4$ is the 4-cycle permutation matrix),
   $$
   \mathrm{rank}(Q_{\text{ns}}) = 3 \quad < \quad \mathrm{rank}_+(Q_{\text{ns}}) = 4.
   $$
   **Proof:** Since $(1, -1, 1, -1)^\top \in \ker(Q_{\text{ns}})$ and the first three rows are linearly independent, $\mathrm{rank}(Q_{\text{ns}}) = 3$. For nonnegative rank, observe that the positive support $\mathrm{supp}(Q_{\text{ns}}) = \{(i, i), (i, (i+1)\bmod 4) : i=0,1,2,3\}$ has exactly **8 positive entries** forming a **bipartite 8-cycle** ($K_{4,4}$ minus two 4-cycles, girth 8). A nonnegative rank-1 matrix $u v^\top \ge 0$ supported inside $\mathrm{supp}(Q_{\text{ns}})$ corresponds to a biclique (all-positive submatrix) $R \times C \subseteq \mathrm{supp}(Q_{\text{ns}})$. Because a bipartite 8-cycle contains **no $K_{2,2}$ (no all-positive $2 \times 2$ submatrix)** and every vertex has degree 2, every biclique inside $\mathrm{supp}(Q_{\text{ns}})$ has $|R| = 1, |C| \le 2$ or $|R| \le 2, |C| = 1$, covering **at most 2 positive entries**. Covering all 8 positive entries therefore requires at least $\lceil 8 / 2 \rceil = 4$ nonnegative rank-1 terms, so $\mathrm{rank}_+(Q_{\text{ns}}) \ge 4$, and trivially $\mathrm{rank}_+(Q_{\text{ns}}) \le 4$. $\blacksquare$
3. **Sufficiency Scope Caveat:** For any **fixed** corridor length $L$ and arbitrary row-stochastic $Q \in \mathbb{R}^{B \times B}$, $c = B$ clones suffice via explicit 1-to-1 clone routing ($B_i \to S_1^{(i)} \to \dots \to S_L^{(i)} \xrightarrow{Q[i,:]} Y$). This fixed-$L$ sufficiency does **not** automatically extend to all mixed-length processes (e.g., odd-even parity alternation on repeated tools can require additional phase-tracking states unless a self-looping branch-dedicated clone is learned).

---

## Proposition 3 (Tight Brier Risk Lower Bound for $c < B$ — Explicit Conditions & Exact Numerical Gaps)

**Assumptions:** (i) uniform entry $P(B=i) = 1/B$; (ii) symmetric exit matrix $Q = \rho I_B + (1-\rho) U_B$ with $\rho \in (0, 1]$ and $U_B = \frac{1}{B}\mathbf{1}\mathbf{1}^\top$; (iii) deterministic hard emissions with $c$ clones per role; (iv) standard linear probabilistic exit readout $\widehat{Q} = M D$ normalized over the $B$ exits; (v) population multiclass Brier score summed over all $B$ classes: $R(\widehat{Q}) = R_{\text{Bayes}} + \frac{1}{B}\|\widehat{Q} - Q\|_F^2$.

**Proposition 3:** Under assumptions (i)–(v), for every integer $1 \le c \le B$:
$$
R(\widehat{Q}) \ge R_c^* \;:=\; R_{\text{Bayes}} + \frac{\max(B - c, 0)}{B}\,\rho^2.
$$
Moreover, this bound is **tight and achievable** by a valid row-stochastic Cloned HMM for every $c \in \{1,\dots,B\}$.

**Proof:**
- *Lower Bound (Eckart-Young):* Since $\mathrm{rank}(\widehat{Q}) \le c$ and $Q = \rho I_B + (1-\rho) U_B$ has eigenvalues $\sigma_1(Q) = 1$ (multiplicity 1, along $\mathbf{1}$) and $\sigma_2(Q) = \dots = \sigma_B(Q) = \rho$ (multiplicity $B - 1$, orthogonal to $\mathbf{1}$), the Eckart-Young-Mirsky theorem yields
  $$
  \|\widehat{Q} - Q\|_F^2 \ge \sum_{k=c+1}^{B} \sigma_k(Q)^2 = (B - c)\rho^2,
  $$
  giving $R(\widehat{Q}) \ge R_{\text{Bayes}} + \frac{B-c}{B}\rho^2$.
- *Exact Achievability via Partition Construction:* Partition $\{1,\dots,B\}$ into $c$ non-empty disjoint groups $G_1,\dots,G_c$ of sizes $m_1,\dots,m_c$ ($\sum_{r=1}^c m_r = B$). Route every branch $i \in G_r$ deterministically to clone $r$ ($M_{i,r} = \mathbf{1}[i \in G_r]$), and set clone $r$'s exit distribution to the group average $D_{r,:} = \frac{1}{m_r}\sum_{i \in G_r} Q_{i,:}$ (which is strictly row-stochastic). For any $i \in G_r$, $\widehat{Q}_{i,j} - Q_{i,j} = \rho(\frac{1}{m_r} - 1)$ if $j = i$, $\rho \frac{1}{m_r}$ if $j \in G_r \setminus \{i\}$, and $0$ otherwise. Hence
  $$
  \|\widehat{Q}_{i,:} - Q_{i,:}\|_2^2 = \rho^2\!\left[\left(1 - \frac{1}{m_r}\right)^2 + (m_r - 1)\frac{1}{m_r^2}\right] = \rho^2\left(1 - \frac{1}{m_r}\right).
  $$
  Summing over all $i \in G_r$ and $r = 1,\dots,c$:
  $$
  \frac{1}{B}\|\widehat{Q} - Q\|_F^2 = \frac{\rho^2}{B}\sum_{r=1}^c m_r\left(1 - \frac{1}{m_r}\right) = \frac{\rho^2}{B}(B - c).
  $$
  Notice this equality holds for **every** non-empty partition $(G_1,\dots,G_c)$ regardless of group sizes $m_r$! $\blacksquare$

**Corrected Numerical Statement (Replacing Round-1's Over-Stated `< 1e-4` Claim):**
For $B = 4, p_{\text{diag}} = 0.9$ ($\rho = 13/15$, $R_{\text{Bayes}} = 0.1866667$):
- Theoretical bounds: $c=1: 0.750000$, $c=2: 0.562222$, $c=3: 0.374444$, $c \ge 4: 0.186667$.
- At $N=5000$ (`finite_sample_em_comparison.csv`, 25 paired seeds):
  - $c=1$: `0.750169` (gap `+1.69e-4` above `0.750000`)
  - $c=2$: `0.562472` (gap `+2.50e-4` above `0.562222`)
  - $c=3$: `0.397171` (gap `+2.27e-2` above `0.374444` due to occasional 2-clone local collapse at $c=3$)
  - $c=5, 6, 8$: `0.186828` (gap **`+1.61e-4`** above $R_{\text{Bayes}}$ on 25 seeds; `+1.79e-4` on Round-1's 10 seeds — matching exact finite-sample expectation $R_{\text{freq}}(5000) - R_{\text{Bayes}} = 1.49\times 10^{-4}$, NOT `< 1e-4`!).

---

## Proposition 4 (Finite-Sample Brier Risk of the Unsmoothed Empirical Exit Estimator — NEW)

**Proposition 4:** Under uniform i.i.d. entry sampling $B_n \sim \mathrm{Unif}(\{1,\dots,B\})$ across $N$ trajectories and a symmetric exit matrix $Q$ with constant row squared norm $\|q_i\|_2^2 = 1 - R_{\text{Bayes}}$, let $\widehat{Q}_{\text{emp}}$ be the unsmoothed empirical frequency estimator with uniform fallback on $K_i = 0$. Then its exact expected population multiclass Brier risk is:
$$
R_{\text{freq}}(N) = R_{\text{Bayes}} + R_{\text{Bayes}} \sum_{k=1}^{N} \binom{N}{k}\!\left(\frac{1}{B}\right)^k\!\left(1-\frac{1}{B}\right)^{N-k}\frac{1}{k} + \left(1 - \frac{1}{B} - R_{\text{Bayes}}\right)\!\left(1 - \frac{1}{B}\right)^N.
$$
As $N/B \to \infty$,
$$
R_{\text{freq}}(N) = R_{\text{Bayes}}\!\left(1 + \frac{B}{N} + \frac{B(B-1)}{N^2} + O\!\left(\frac{B^3}{N^3}\right)\right).
$$

**Proof:** Provided in full in [`finite_sample_theory.md`](finite_sample_theory.md) and cross-validated against 100,000-trial Monte Carlo across $N \in [20, 10000]$ (all $|z| \le 2.09$). **Scope Caveat:** Proposition 4 characterizes the specific unsmoothed empirical estimator $\widehat{Q}_{\text{emp}}$; it is NOT an information-theoretic minimax lower bound for regularized/shrinkage estimators.

---

## Additional Theoretical Corrections

1. **Multi-Workflow Eviction Utility $V(a)$ (NOT Belady Optimal):**
   - $V(a) = \sum_w \sum_{h=1}^H \gamma^{h-1} P_w(\Delta_{w,a} = h) = \sum_w P_w(\Delta_{w,a} \le L_w)$ (for truncated geometric horizon $L_w \sim \mathrm{Geom}(1-\gamma) \wedge H$) is proven optimal for **static equal-size Top-$K$ expected discounted first-reuse selection**, with truncation error $0 \le V_\infty(a) - V_H(a) \le W\gamma^H$. It is **NOT** a general probabilistic Belady MIN theorem (as proven by explicit dynamic counterexample).
2. **Dense All-Target First-Hitting Precomputation Complexity:**
   - Single target: $O(H S^2)$. All $|\mathcal{A}|$ targets simultaneously: **$O(H S^2 |\mathcal{A}|)$** where $S = c|\mathcal{A}|$.
3. **Fixed-$\lambda = 0.98$ Online Dwell Shrinkage:**
   - Under fixed $\lambda = 0.98$, $N_\infty = 50$, so $\hat{p}_t$ converges in distribution to a stationary random variable with mean $0.30693 p_0 + 0.69307 p_{\text{true}}$, persistent SD $0.06965\sqrt{p_{\text{true}}(1-p_{\text{true}})}$, and drift half-life $34.31$ observations (NOT deterministic convergence to $0.3 p_0 + 0.7 p_{\text{true}}$ or $p_{\text{true}}$).
