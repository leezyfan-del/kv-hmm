# Theoretical Analysis & Numerical Cross-Verification

This document provides formal statements, explicit assumptions, complete proofs, counterexamples, and numerical cross-verification for the four theoretical propositions governing fixed-order Markov chains and Cloned HMMs on shared-corridor multi-agent workflows.

---

## Proposition 1 (Fixed-Window Memory Limitation)

**Assumptions.** Consider a workflow process generating trajectories $(B, O_1, \dots, O_L, Y)$ where $B \in \{1, \dots, B_{\max}\}$ is the entry branch, $(O_1, \dots, O_L) = (s_1, \dots, s_L)$ is a deterministic sequence of $L$ shared roles identical across all branches (i.e., $O_{1:L} \perp B$), and $Y \in \{1, \dots, B_{\max}\}$ is the exit role drawn from $P(Y=j \mid B=i) = Q_{ij}$.

**Statement.** For any fixed-window predictor $f(O_{L-k+1:L})$ that conditions only on the last $k \le L$ observable roles before exit:
1. $I(B; O_{L-k+1:L}) = 0$ and $I(Y; O_{L-k+1:L}) = 0$.
2. The Bayes-optimal Top-1 exit accuracy is $A_k^* = \max_j P(Y=j)$, and the Bayes-optimal multiclass Brier score is $\mathrm{BS}_k^* = 1 - \sum_j P(Y=j)^2$.
3. Under Protocol B (uniform entry $P(B=i)=1/4$, symmetric noise $Q_{ii}=0.9, Q_{ij}=0.1/3$ for $j\neq i$), $P(Y=j)=1/4$ for all $j$, yielding $A_k^* = 0.25$ and $\mathrm{BS}_k^* = 0.75$.

**Proof.** Since $L \ge k$, the window $W_k = O_{L-k+1:L} = (s_{L-k+1}, \dots, s_L)$ is a constant deterministic tuple with zero entropy ($H(W_k) = 0$). Hence $0 \le I(Y; W_k) \le H(W_k) = 0$, so $P(Y=j \mid W_k) = P(Y=j)$. Any classifier $\hat{y}(W_k)$ achieves $\mathbb{E}[\mathbb{I}[\hat{y}(W_k)=Y]] = P(Y=\hat{y}(W_k)) \le \max_j P(Y=j)$. For multiclass Brier, for any probability vector $p$ on the simplex:
$$\mathbb{E}_{Y}[\|p - e_Y\|_2^2] = 1 - 2\sum_j p_j P(Y=j) + \sum_j p_j^2 = \Big(1 - \sum_j P(Y=j)^2\Big) + \sum_j (p_j - P(Y=j))^2 \ge 1 - \sum_j P(Y=j)^2,$$
with equality iff $p_j = P(Y=j)$. Substituting $P(Y=j)=1/4$ gives $A_k^*=0.25$ and $\mathrm{BS}_k^* = 1 - 4(1/16) = 0.75$. $\square$

**Numerical Verification (`results/theory_verification.json`, `results/exp1_summary.csv`).**
- Across all $L \in \{1, 2, 3, 4, 6, 8\}$ and all $k \le L$ (30 paired data seeds, $N_{\text{train}}=600$), exact population exit accuracy of `Markov-k` is **identically `25.00%`** (`0.2500`).
- Separating the three error sources at $N_{\text{train}}=60, N_{\text{test}}=40$ ($L=k \in \{1,2,4,8\}$, 20 seeds):
  - **Theoretical Bayes optimal**: $A^* = 0.2500$, $\mathrm{BS}^* = 0.7500$.
  - **Finite-train estimation error** (exact population Brier of empirical `Markov-k` fitted on $N_{\text{train}}=60$): $\mathrm{BS}_{\text{pop}} = 0.7644$ (**excess $= +0.0144$**).
  - **Finite-test sampling variance** ($N_{\text{test}}=40$): empirical test Top-1 has mean `26.0%` with **SD `7.09%`** (matching binomial SE $\sqrt{0.25\times 0.75/40} = 6.85\%$), explaining why the original unpaired 40-test run fluctuated across `17.5%–32.5%`.

---

## Proposition 2 (Clone-Count Rank Lower Bound & Nonnegative Rank Distinction)

**Assumptions.** Consider a deterministic-emission Cloned HMM where each observable role $a \in \mathcal{A}$ emits from $c$ disjoint hidden clones $\mathcal{S}_a = \{(a,1), \dots, (a,c)\}$ ($E_{s,a} = \mathbb{I}[s \in \mathcal{S}_a]$), and next-role prediction at corridor exit is computed via standard HMM readout $P_{\theta}(Y=j \mid B=i, O_{1:L}) = \sum_{k=1}^c P_{\theta}(Z_L = (s_L, k) \mid B=i, O_{1:L}) \cdot P_{\theta}(Y=j \mid Z_L=(s_L, k))$.

**Statement.**
1. Let $M \in \mathbb{R}_{\ge 0}^{B \times c}$ with $M_{ik} = P_{\theta}(Z_L=(s_L, k) \mid B=i, O_{1:L})$ and $D \in \mathbb{R}_{\ge 0}^{c \times B}$ with $D_{kj} = P_{\theta}(Y=j \mid Z_L=(s_L, k))$. Then the model-induced entry-to-exit matrix satisfies $\widehat{Q} = M D$, which implies:
   $$\operatorname{rank}(\widehat{Q}) \le \operatorname{rank}_+(\widehat{Q}) \le c,$$
   where $\operatorname{rank}_+(\cdot)$ denotes the **nonnegative rank**. Hence exact representation of $Q$ ($\widehat{Q} = Q$) requires $c \ge \operatorname{rank}_+(Q) \ge \operatorname{rank}(Q)$. In particular, if $\operatorname{rank}(Q) = B$, then $c \ge B$ is strictly necessary.
2. **Sufficiency & Explicit Construction ($c=B$)**: For any $L \ge 1$ and any row-stochastic $Q \in \mathbb{R}_{\ge 0}^{B \times B}$, $c = B$ clones per shared role are **sufficient** to represent $Q$ exactly: set $T_{(P_i, 0), (s_1, i)} = 1$, $T_{(s_\ell, i), (s_{\ell+1}, i)} = 1$ for $\ell=1,\dots,L-1$, and $T_{(s_L, i), (Y_j, 0)} = Q_{ij}$. Then forward filtering yields $M = I_B$ and $D = Q$, so $\widehat{Q} = I_B Q = Q$ for arbitrary corridor length $L$.
3. **Important Caveat — Ordinary Rank Is Necessary, Not Always Sufficient**: In general, $\operatorname{rank}_+(Q)$ can strictly exceed $\operatorname{rank}(Q)$ for $B \ge 4$. Consider the nested-squares row-stochastic matrix (Berman & Plemmons / Cohen & Rothblum):
   $$Q_{\text{ns}} = \frac{1}{2}\begin{pmatrix} 1 & 1 & 0 & 0 \\ 0 & 1 & 1 & 0 \\ 0 & 0 & 1 & 1 \\ 1 & 0 & 0 & 1 \end{pmatrix}.$$
   Since $r_1 - r_2 + r_3 - r_4 = 0$, $\operatorname{rank}(Q_{\text{ns}}) = 3$ (singular values $[1, 1/\sqrt{2}, 1/\sqrt{2}, 0]$). However, any nonnegative rank-1 outer product $u v^T \le Q_{\text{ns}}$ can cover at most 2 nonzero entries (since $Q_{\text{ns}}$ has no $2\times 2$ all-positive submatrix), so covering all 8 nonzeros requires at least 4 nonnegative factors: $\operatorname{rank}_+(Q_{\text{ns}}) = 4 > 3$. Our numerical NMF check (`results/theory_verification.json`) confirms best rank-3 row-stochastic approximation error $\|Q_{\text{ns}} - M D\|_F = 0.4106 > 0$. Therefore, the paper states **$c \ge \operatorname{rank}_+(Q) \ge \operatorname{rank}(Q)$** and never claims ordinary rank sufficiency in general.
4. **Distinction Between Conditional Distribution Representation and Top-1 Classification**: Exact distribution representation requires $\widehat{Q} = Q$ ($c \ge \operatorname{rank}_+(Q)$). Top-1 accuracy can sometimes be achieved with fewer clones ONLY if multiple branches share the exact same argmax exit; whenever all $B$ branches have distinct unique argmax exits (as in Protocol B), every distinct clone can output at most one argmax exit, so achieving optimal Top-1 accuracy $0.90$ ALSO requires at least $c \ge B$ distinct clones (`results/exp2_branch_summary.csv` confirms $\operatorname{rank}(\widehat{Q}) = \min(c, B)$ across all $B \in \{2,3,4,6,8\}$).

---

## Proposition 3 (Tight Clone-Count Brier Lower Bound)

**Assumptions.** Under Protocol B with $B$ uniform entry branches ($P(B=i)=1/B$) and symmetric exit matrix $Q = \rho I_B + (1 - \rho) U_B$, where $U_B = \frac{1}{B}\mathbf{1}\mathbf{1}^T$, $q_{\text{diag}} = 0.9$, $q_{\text{off}} = 0.1/(B-1)$, and $\rho = q_{\text{diag}} - q_{\text{off}}$ (for $B=4$: $\rho = 13/15 \approx 0.8666667$).

**Statement.** For any Cloned HMM with $c$ clones per shared role (so $\operatorname{rank}(\widehat{Q}) \le c$) and valid row-stochastic prediction rows $\hat{q}_i$ over the $B$ exit roles:
$$\mathrm{BS}(\widehat{Q}) \;\ge\; \mathrm{BS}_{\text{Bayes}} + \frac{\max(0, B - c)}{B}\,\rho^2,$$
where $\mathrm{BS}_{\text{Bayes}} = 1 - q_{\text{diag}}^2 - (B-1) q_{\text{off}}^2$. Moreover, **this lower bound is strictly tight (achievable by valid row-stochastic Cloned HMM parameters)** for every $c \in \{1, \dots, B\}$ and every corridor length $L \ge 1$.

**Proof.**
*Lower Bound*: For uniform entry $P(B=i)=1/B$, the population multiclass Brier decomposes orthogonally into Bayes risk plus squared Frobenius error:
$$\mathrm{BS}(\widehat{Q}) = \frac{1}{B}\sum_{i=1}^B \mathbb{E}_{Y\sim q_i}\!\left[\|\hat{q}_i - e_Y\|_2^2\right] = \mathrm{BS}_{\text{Bayes}} + \frac{1}{B}\|Q - \widehat{Q}\|_F^2.$$
Because $Q = \rho I_B + (1-\rho)U_B$ is symmetric, its singular values are $\sigma_1(Q) = 1$ (multiplicity 1) and $\sigma_2(Q) = \dots = \sigma_B(Q) = \rho$ (multiplicity $B-1$). By the Eckart–Young–Mirsky theorem, any matrix $\widehat{Q}$ of rank at most $c \le B$ satisfies:
$$\|Q - \widehat{Q}\|_F^2 \ge \sum_{k=c+1}^{B} \sigma_k(Q)^2 = (B - c)\,\rho^2,$$
yielding $\mathrm{BS}(\widehat{Q}) \ge \mathrm{BS}_{\text{Bayes}} + \frac{B - c}{B}\rho^2$.

*Tightness / Achievability*: Partition the $B$ branches into $c$ non-empty disjoint groups $G_1, \dots, G_c$ of sizes $g_1, \dots, g_c$ ($\sum_{m=1}^c g_m = B$). Assign all branches $i \in G_m$ deterministically to clone $m$ along the corridor ($M_{im} = \mathbb{I}[i \in G_m]$, row-stochastic), and set clone $m$'s readout row to the group centroid $D_{m, \cdot} = \frac{1}{g_m}\sum_{i \in G_m} Q_{i, \cdot}$ (row-stochastic). Inside each group $G_m$ of size $g_m$, each row $i \in G_m$ differs from the group centroid by $\rho(1 - 1/g_m)$ on entry $i$ and $-\rho/g_m$ on the other $g_m - 1$ entries of $G_m$, contributing squared error:
$$\|Q_{i,\cdot} - D_{m,\cdot}\|_2^2 = \rho^2\left(1 - \frac{1}{g_m}\right)^2 + (g_m - 1)\frac{\rho^2}{g_m^2} = \rho^2\left(1 - \frac{1}{g_m}\right).$$
Summing over all $i \in G_m$ yields $(g_m - 1)\rho^2$; summing over $m=1,\dots,c$ yields $\sum_{m=1}^c (g_m - 1)\rho^2 = (B - c)\rho^2$, **matching the Eckart–Young lower bound identically** for every non-empty partition! $\square$

For $B=4, q_{\text{diag}}=0.9$: $\mathrm{BS}_{\text{Bayes}} = 1 - 0.81 - 3(0.1/3)^2 = 0.1866667$, $\rho^2/4 = 169/900 \approx 0.1877778$, giving exact theoretical bounds:
- $c=1$: `0.7500`, $c=2$: `0.5622`, $c=3$: `0.3744`, $c \ge 4$: `0.1867`.

**3-Curve Decomposition (`results/theory_brier_curves.csv`, $B=4, L=4$):**

| $c$ | Theory Bound | Explicit Construction | EM ($N=60$) | EM ($N=600$) | EM ($N=5000$) | Dominant Gap Diagnosis |
| :---: | ---: | ---: | ---: | ---: | ---: | :--- |
| 1 | 0.7500 | 0.7500 | 0.7655 ± 0.0122 | 0.7512 ± 0.0012 | 0.7501 ± 0.0001 | Pure representation gap (+0.5633) |
| 2 | 0.5622 | 0.5622 | 0.5855 ± 0.0183 | 0.5640 ± 0.0014 | 0.5625 ± 0.0002 | Representation gap (+0.3756); EM matches bound |
| 3 | 0.3744 | 0.3744 | 0.4116 ± 0.0604 | 0.3758 ± 0.0009 | 0.3746 ± 0.0001 | Representation gap (+0.1878); EM matches bound |
| **4** | **0.1867** | **0.1867** | **0.3468 ± 0.0876** | **0.2255 ± 0.0771** | **0.2750 ± 0.0945** | **Zero rep. gap; severe EM optimization gap at exact rank $c=B$!** |
| **5** | 0.1867 | 0.1867 | 0.2368 ± 0.0798 | **0.1879 ± 0.0007** | **0.1868 ± 0.0001** | **+1 slack clone eliminates EM optimization gap!** |
| **6** | 0.1867 | 0.1867 | 0.2088 ± 0.0442 | **0.1879 ± 0.0007** | **0.1868 ± 0.0001** | Within `0.0001` of Bayes optimal; zero overfitting |
| **8** | 0.1867 | 0.1867 | 0.1999 ± 0.0096 | **0.1879 ± 0.0007** | **0.1868 ± 0.0001** | Lowest variance even at $N=60$ (`±0.0096`) |

**Key Theoretical + Empirical Insight**: This 3-curve decomposition cleanly separates **representation gap** (vanishes at $c=4$, proven by Explicit Construction = `0.1867`), **statistical estimation error** (`0.1999 → 0.1879 → 0.1868` as $N$ grows from `60 → 600 → 5000` at $c=8$), and **EM optimization gap** (pronounced at the tight rank boundary $c = B = 4$, where `N=5000` still suffers `0.2750` due to clone-collision local optima, and completely resolved by mild clone over-parameterization $c \in \{5, 6, 8\}$!). The exact same phenomenon repeats at $B=8, L=2$ (`results/exp2_branch_summary.csv`): `c=8` yields `0.2352` (`85.0%`), while `c=10` recovers **`0.1913` (`90.0%`)** against theory `0.1886`.

---

## Proposition 4 (Information Retention Along the Corridor: $I(B; Z_\ell)$)

**Definition.** For a learned Cloned HMM at corridor position $\ell \in \{1, \dots, L\}$, define the joint distribution over entry branch $B$ and filtered latent clone $Z_\ell \in \{1, \dots, c\}$ by:
$$P(B = b, Z_\ell = k) = \pi_b\, P_{\theta}(Z_\ell = (s_\ell, k) \mid B = b, s_1, \dots, s_\ell), \qquad P(Z_\ell = k) = \sum_{b=1}^B P(B=b, Z_\ell=k).$$
The branch mutual information retained at position $\ell$ is:
$$I(B; Z_\ell) = \sum_{b=1}^B \sum_{k=1}^c P(B=b, Z_\ell=k) \log_2 \frac{P(B=b, Z_\ell=k)}{\pi_b P(Z_\ell = k)} \;\le\; \min\big(\log_2 B,\, \log_2 c\big).$$
By the **Data Processing Inequality (DPI)** along the Markov chain $B \to Z_1 \to Z_2 \to \dots \to Z_L$, $I(B; Z_1) \ge I(B; Z_2) \ge \dots \ge I(B; Z_L) \ge 0$. For $B=4$, the maximum is $\log_2 4 = 2.0$ bits.

**Empirical Findings (`results/theory_mi_corridor.csv`, $L=8$, 20 seeds):**
- **DPI holds monotonically** for every configuration.
- **`predecessor_det` (original runtime initializer)** shows a dramatic cliff: **`1.999 bits` at $\ell=1$** (perfect separation because `SharedTool_1` has 4 distinct predecessors `Planner_0..3`), then **instantaneously collapses to `0.000 bits` at $\ell=2 \dots 8$** because `SharedTool_2` has only 1 immediate predecessor (`SharedTool_1`), triggering symmetry-induced degeneracy!
- **`symmetric` init** stays at **`0.000 bits`** from $\ell=1$ through $\ell=8$.
- **`dirichlet_1.0` at $L=8$** decays noticeably under a 180-iteration budget (`c=4, R=1`: `0.189 → 0.035 bits`; `c=4, R=10`: `0.605 → 0.335 bits`), quantifying how deep-corridor EM credit assignment weakens when initialization rows are diffuse (`Dir(1.0)`), motivating sharper sparse initialization and higher budgets examined in Experiment 3.
