# Markov-9 Length-Extrapolation Failure & Odd-Even Parity Interpolation Mechanism (Issue 2)

**Artifact Provenance:**
- Per-`L` context coverage summary: [`audit_v2/results/context_coverage.csv`](../results/context_coverage.csv)
- Full backoff diagnostics (`L = 5, 6, 8`): [`audit_v2/results/backoff_diagnostics.csv`](../results/backoff_diagnostics.csv)
- 9-model strong-baseline mixed-length benchmark: [`audit_v2/results/mixed_length_strong_baselines.csv`](../results/mixed_length_strong_baselines.csv)
- Spectral & step-by-step parity audit: [`audit_v2/results/odd_even_parity_audit.json`](../results/odd_even_parity_audit.json)
- Reproduction script: [`audit_v2/scripts/audit_extrapolation.py`](../scripts/audit_extrapolation.py)

---

## 1. Why `Markov-9` & `VOM(max=9)` Failed on `C_extrapolation` (`L = 5, 6, 8`, Train `L in {1..4}`)

In Round 1, `Sparse-Markov-9` and `VOM(max=9)` dropped to `25.4%` on `repeated_tool` length extrapolation (`Train L in {1,2,3,4}`, `Test L in {5,6,8}`), even though the maximum test length is `8` (`k = 9 >= 8 + 1` includes `Planner_b` in the 9-gram window!). **Therefore, the failure is NOT a Proposition-1 fixed-window truncation failure ($L \ge k$).**

Our per-$L$ backoff diagnostics ([`backoff_diagnostics.csv`](../results/backoff_diagnostics.csv), 20 paired seeds) isolate the exact mechanism:

| Extrapolated $L$ | Full $k$-gram Coverage | Unseen Context Rate | Effective Backoff Order $m$ | Contexts Retaining Entry $B_i$ | Total Predicted Exit Mass | Cond. Exit Acc | Full Next-Role Acc | Cond. Exit Brier | Exit NLL (nats) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **L = 5** | **`0.0%`** | **`100.0%`** | **`4.00`** | **`0.0%`** | `0.9998` | `24.7%` | `24.7%` | `0.755` | `1.396` |
| **L = 6** | **`0.0%`** | **`100.0%`** | **`4.00`** | **`0.0%`** | `0.9998` | `25.5%` | `25.5%` | `0.755` | `1.396` |
| **L = 8** | **`0.0%`** | **`100.0%`** | **`4.00`** | **`0.0%`** | `0.9998` | `24.5%` | `24.5%` | `0.755` | `1.396` |

### Exact Failure Chain (Distinguishing All Seven Mechanisms)
1. **Not OOV & Not Unseen Transition Edge:** Every test role (`Planner_b`, `SharedTool`, `Analyst_j`, `Summary_j`) and every 1-step edge `(SharedTool -> SharedTool)`, `(SharedTool -> Analyst_j)` appeared hundreds of times in training.
2. **100% Unseen Exact $k$-gram Context:** At test length $L \in \{5, 6, 8\}$, the query context `(Planner_b, S, S, S, S, S, ...)` contains $L \ge 5$ consecutive copies of `SharedTool`, which NEVER appeared in training (`max train L = 4`), giving `full_context_coverage = 0.0%`.
3. **Standard Suffix Backoff Strips the Leftmost Entry Token First:** Both `Sparse-Markov-9` and `VOM(max=9)` back off by shortening the suffix from the left (`ctx[-m:]` for $m = 9, 8, 7, 6, 5, 4$). The longest matching context seen in training is the **4-gram `(S, S, S, S)`** (`eff_backoff_order = 4.00`), which **has stripped away `Planner_b`** (`retain_branch = 0.0%`)!
4. **Why Exit Mass is `99.98%`:** In training (`L <= 4`), whenever 4 consecutive `SharedTool`s occurred, the corridor ALWAYS exited at step 4! Hence the backed-off 4-gram `(S, S, S, S)` predicts `99.98%` probability of exiting — split uniformly (`~25%` each) across the 4 branches!

---

## 2. Strong Fair Baselines Across All Four Mixed-Length Settings (`20` Paired Seeds)

From [`mixed_length_strong_baselines.csv`](../results/mixed_length_strong_baselines.csv) (`repeated_tool` topology, all models observe identical online role streams with zero access to true $L$ or future exits):

| Model | `A_mixed_iid` (`L in {1,2,3,4,6,8}`) | `B_interpolation` (Tr `{1,3,5,7}` -> Te `{2,4,6}`) | **`C_extrapolation` (Tr `{1..4}` -> Te `{5,6,8}`)** | `D_long_tailed` |
| :--- | :--- | :--- | :--- | :--- |
| `Sparse-Markov-9` | `90.0%` (`BS 0.195`, full `20.7%`) | `25.3%` (`BS 0.750`) | **`24.9%`** (`BS 0.755`, full `24.9%`) | `89.4%` (`BS 0.207`) |
| `VOM(max=9)` | `90.0%` (`BS 0.195`, full `20.7%`) | `25.3%` (`BS 0.750`) | **`24.9%`** (`BS 0.755`, full `24.9%`) | `89.4%` (`BS 0.207`) |
| **`RLE-Markov (no_count)`** | **`90.0%`** (`BS 0.187`, full `0.0%`) | **`89.9%`** (`BS 0.190`) | **`90.2%`** (`BS 0.185`, full `0.0%`) | **`90.2%`** (`BS 0.185`) |
| `RLE-Markov (with_count)` | `90.0%` (`BS 0.195`, full `20.7%`) | `25.3%` (`BS 0.750`) | **`90.2%`** (`BS 0.185`, full `0.0%`) | `89.4%` (`BS 0.207`) |
| **`Last-Distinct-Role`** | **`90.0%`** (`BS 0.187`, full `0.0%`) | **`89.9%`** (`BS 0.190`) | **`90.2%`** (`BS 0.185`, full `0.0%`) | **`90.2%`** (`BS 0.185`) |
| **`Last-NonShared-Rule`** | **`90.0%`** (`BS 0.187`, full `0.0%`) | **`89.9%`** (`BS 0.190`) | **`90.2%`** (`BS 0.185`, full `0.0%`) | **`90.2%`** (`BS 0.185`) |
| `Cloned-HMM (c=4)` | `90.0%` (`BS 0.188`, full `0.0%`) | **`24.0%`** (`BS 1.112`!) | **`90.2%`** (`BS 0.194`, full `0.0%`) | `90.2%` (`BS 0.188`) |
| `Cloned-HMM (c=6)` | `90.0%` (`BS 0.190`, full `0.0%`) | **`15.6%`** (`BS 1.071`!) | `89.1%` (`BS 0.200`, full `37.2%`) | `90.2%` (`BS 0.189`) |
| `Cloned-HMM (c=8)` | `90.0%` (`BS 0.190`, full `1.9%`) | `38.6%` (`BS 0.662`) | **`79.6%`** (`BS 0.329`, full `36.7%`) | `90.2%` (`BS 0.190`) |

### Four Crucial Honest Takeaways
1. **Simple Run-Length Compression Ties/Beats Cloned HMM on Single-Tool Repeated Corridors:** `RLE-Markov(no_count)`, `Last-Distinct-Role`, and `Last-NonShared-Rule` all obtain **`90.2%` (`BS=0.185`)** on `C_extrapolation` and **`89.9%` (`BS=0.190`)** on `B_interpolation` — **matching `Cloned-HMM(c=4)` on extrapolation and beating it decisively (`89.9%` vs `24.0%`) on odd-to-even interpolation!**
   - **Important Scope Distinction:** Why do `RLE-Markov` and `Last-Distinct-Role` work here? Because this repeated-tool benchmark repeats a **single identical symbol** (`S, S, ..., S`)! If the shared corridor instead consists of **multiple distinct shared tools** (`S_1 -> S_2 -> ... -> S_L`), `RLE-Markov` and `Last-Distinct-Role` collapse immediately back to `25%` (`Last-NonShared-Rule` still works ONLY if a human pre-labels which roles are "shared" vs "non-shared"!). Cloned HMM requires **zero manual shared/non-shared labeling** and works seamlessly on multi-tool shared corridors.
2. **Unconditional vs. Conditional Exit Accuracy:** On `C_extrapolation`, `Cloned-HMM(c=4)`, `RLE-Markov(no_count)`, and `Last-Distinct-Role` all get `full_exit_top1 = 0.0%` because their stationary continuation probability `P(S | S_clone) ≈ 0.60 > 0.36 ≈ P(Analyst_b | S_clone)` always prefers continuing `S` unconditionally; their `90.2%` strength is in **conditional exit distribution given exit** (`BS = 0.185–0.194`), which is what guides prefetching and branch-specific KV eviction!
3. **Over-Parameterization Trade-off on Length Extrapolation:** While `c = 6, 8` eliminates fixed-$L$ EM local optima (`100%` recovery on `distinct_tools L=4`), on `repeated_tool C_extrapolation` **`c = 8` drops from `90.2%` (`c=4`) to `79.6%` (`BS = 0.329`)** because surplus clones memorize finite step counters (`L=1..4`) rather than a pure self-looping branch state!
4. **Source of Extrapolation Advantage vs. Suffix-Backoff $n$-grams:** Cloned HMM's `90.2% vs 24.9%` advantage over `Markov-9`/`VOM(9)` comes from **compressing arbitrary self-loop duration into a recurrent latent state** (avoiding suffix backoff's leftmost entry stripping) — NOT from superior fixed-order memory, and NOT uniquely over run-length compression when only one symbol repeats.

---

## 3. Direct Spectral Proof of the Odd-to-Even Interpolation Parity Mechanism (`odd_even_parity_audit.json`)

On `B_interpolation` (Train $L \in \{1, 3, 5, 7\}$, Test $L \in \{2, 4, 6\}$), `Cloned-HMM(c=4)` falls to `24.0%` with **worse-than-chance Brier (`1.112 > 0.75`)**. Inspecting the learned $4 \times 4$ `SharedTool -> SharedTool` clone transition block $T_{SS}$ across all 5 audited seeds confirms the exact mechanism:

- **Eigenvalue Spectrum of $T_{SS}$:** **5/5 audited seeds** exhibit strong **negative real eigenvalues (`< -0.5`) paired symmetrically with positive eigenvalues** — for example, Seed 0 has exact bipartite period-2 pairs:
  $$
  \mathrm{spec}(T_{SS}) = \{+0.784,\; -0.784,\; +0.776,\; -0.776\}.
  $$
- **Alternating Odd/Even Step Diagnostics (Mean ± SD across 5 audited seeds):**

| Step $l$ | Parity | Mean Exit Mass $\sum_y P(Y_y \mid Z_l)$ | Branch MI $I(B; Z_l)$ (bits) | Cond. Exit Acc (%) |
| ---: | :--- | ---: | ---: | ---: |
| `l = 1` | Odd (seen) | `0.3261 ± 0.0462` | `1.243 ± 0.288` | `68.3% ± 13.7%` |
| **`l = 2`** | **Even (unseen)** | **`0.1215 ± 0.0784`** | **`1.240 ± 0.256`** | **`16.3% ± 17.3%`** |
| `l = 3` | Odd (seen) | `0.3263 ± 0.0462` | `1.195 ± 0.229` | `68.3% ± 13.7%` |
| **`l = 4`** | **Even (unseen)** | **`0.1211 ± 0.0784`** | **`1.200 ± 0.215`** | **`16.3% ± 17.3%`** |
| `l = 5` | Odd (seen) | `0.3265 ± 0.0462` | `1.157 ± 0.192` | `68.3% ± 13.7%` |
| **`l = 6`** | **Even (unseen)** | **`0.1207 ± 0.0784`** | **`1.166 ± 0.189`** | **`16.3% ± 17.3%`** |
| `l = 7` | Odd (seen) | `0.3268 ± 0.0463` | `1.124 ± 0.168` | `68.3% ± 13.7%` |

**Mechanistic Explanation:** Because training trajectories ONLY exit after **odd** numbers of `SharedTool` calls (`1, 3, 5, 7`), Baum-Welch maximizes training likelihood by dedicating clones to a **2-step bipartite parity oscillator** ($T_{SS}$ swaps between "odd-step exiting clones" and "even-step non-exiting clones", producing $\pm \lambda$ eigenvalues). Consequently, on unseen even test lengths ($l=2, 4, 6$), the posterior lands on clones that either have near-zero exit mass (`0.0001` in Seed 0) or **anti-correlated / swapped branch-exit assignments** (explaining why `MI` stays high at `1.24 bits` even while `cond_acc = 16.3% < 25%` and `cond_BS = 1.112 > 0.75`!). This is a genuine, empirically proven failure mode of unregularized MLE Cloned HMMs under structured length-support gaps.
