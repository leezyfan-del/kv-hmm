# Cache Contribution & Strong-Baseline Replay Audit (Issue 4)

> **STRICT PROVENANCE DISTINCTION:** All numbers in this report are **synthetic equal-slot prefix cache replay** (`audit_v2/scripts/eval_strong_baseline_replay.py`) on Protocol B shared-corridor traces. They are **NOT** real SGLang GPU/Host end-to-end latency measurements (for real 1× A800 80GB SGLang results, see `PAPER_STATS_SUMMARY.md`, `EXTRA_BASELINES_REPORT.md`, and `ABLATION_REPORT.md`).

**Artifact Provenance:**
- Full primary-key per-seed replay log (with `trace_sha256`): [`audit_v2/results/replay_by_L_K.csv`](../results/replay_by_L_K.csv)
- 11-policy single-stream summary: [`audit_v2/results/replay_strong_baselines.csv`](../results/replay_strong_baselines.csv)
- Multi-workflow concurrent replay (`W in {1,4,8,16,32}`): [`audit_v2/results/replay_concurrency.csv`](../results/replay_concurrency.csv)
- Component ablation (Predictor × Eviction Scoring Rule): [`audit_v2/results/replay_component_ablation.csv`](../results/replay_component_ablation.csv)

---

## 1. Full Primary-Key Reconciliation & Single-Stream 11-Policy Comparison (`W = 1`, 20 Paired Seeds)

Every policy below runs on the **exact same request stream per `(L, seed)`** (`topology=distinct_shared_tools`, `B=4`, `W=1`, `N_train=600`, `N_test_episodes=120` -> `840` requests at `L=4`, `1080` requests at `L=6`, `initial_cache_state=cold_empty`, `admission=always_admit_on_miss`, `prefetch=none`, `H=12`, `gamma=0.75`, equal-slot capacity `K` so Belady MIN is strictly optimal for request hit rate). High-order Markov/VOM baselines use **exact reachable-context DP** (zero OOM, zero pruning).

### Table 1A: Single-Stream Replay (`L = 4`, `|A| = 16`, `W = 1`, 20 Seeds)

| Policy | `K=6` Req Hit (%) | `K=6` Tok Hit (%) | `K=6` vs Mk-1 | `K=8` Req Hit (%) | `K=8` Tok Hit (%) | `K=8` vs Mk-1 | `K=8` vs Belady |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LRU` | `0.00%` | `0.00%` | `-60.08 pp` | `67.05%` | `51.45%` | `-3.34 pp` | `-11.02 pp` |
| `Markov-1` | `60.08%` | `44.74%` | `0.00 pp` | `70.39%` | `53.44%` | `0.00 pp` | `-7.68 pp` |
| `Markov-2` | `60.08%` | `44.74%` | `0.00 pp` | `70.39%` | `53.44%` | `0.00 pp` | `-7.68 pp` |
| `Sparse-Markov-(L+1)` | `60.08%` | `44.73%` | `0.00 pp` | `70.39%` | `53.44%` | `0.00 pp` | `-7.68 pp` |
| `VOM(max=9)` | `60.08%` | `44.73%` | `0.00 pp` | `70.39%` | `53.44%` | `0.00 pp` | `-7.68 pp` |
| `Last-NonShared-Rule` | `60.08%` | `44.73%` | `0.00 pp` | `70.39%` | `53.44%` | `0.00 pp` | `-7.68 pp` |
| `Cloned-HMM(c=4)` | `60.08%` | `44.07%` | `0.00 pp` | `70.08%` | **`54.53%`** | `-0.31 pp` | `-7.99 pp` |
| `Cloned-HMM(c=6)` | `60.08%` | `44.12%` | `0.00 pp` | `70.11%` | **`54.48%`** | `-0.28 pp` | `-7.96 pp` |
| `Cloned-HMM(c=8)` | `60.08%` | `44.08%` | `0.00 pp` | `70.21%` | **`54.88%`** | `-0.18 pp` | `-7.87 pp` |
| `Oracle-A-Probabilistic` | `60.08%` | `44.74%` | `0.00 pp` | `70.39%` | `53.44%` | `0.00 pp` | `-7.68 pp` |
| `Oracle-B-Belady-MIN` | **`66.47%`** | **`50.02%`** | `+6.39 pp` | **`78.08%`** | **`67.41%`** | `+7.68 pp` | `0.00 pp` |

### Critical Negative Finding on Single-Stream (`W = 1`) Replay
1. **Why Round-1's `Cloned-HMM` beat `Markov-1` by `+1.4 pp` at `W=1, K=6` (`61.4%` vs `60.0%`), whereas here BOTH tie `Oracle-A` at `60.08%`:**
   - In Round 1 `eval_first_hitting.py`, the episode's `active_preds` was not cleared after `Summary_y`, and `Cloned-HMM`'s right-censored smoothing row assigned tiny positive score to `Planner_b` across episode boundaries, accidentally nudging tie-breaking! Once episode boundaries are cleanly handled (`active_preds.pop` on termination), **ALL 9 predictive policies including `Markov-1` and `Oracle-A-Probabilistic` obtain identical `60.08%` at `L=4, K=6` and `68.90%` at `L=6, K=8`!**
2. **Honest Conclusion for Single-Stream (`W = 1`):** In a single non-interleaved workflow (`W=1`), **`Markov-1` already captures ~100% of the realizable online eviction gain over `LRU`** (`0.00% -> 60.08%` at `L=4, K=6`; `0.00% -> 68.90%` at `L=6, K=8`), because preserving the deterministic shared corridor `S1..SL` prevents LRU's full-cycle thrashing. History-aware branch prediction (`Cloned-HMM` / `Sparse-Markov-(L+1)` / `Oracle-A`) adds **0.00 pp** on equal-slot single-stream request hit rate (though `Cloned-HMM` improves token-weighted hit rate by `+1.0–1.4 pp` at `K=8` because `Analyst_j` prefixes are 4× larger than `SharedTool` prefixes!).

---

## 2. Where History-Aware Prediction & Aggregation ACTUALLY Matter: Multi-Workflow Concurrency (`W in {1, 4, 8, 16, 32}`)

When `W >= 4` concurrent workflows interleave on a shared prefix cache (`L=4`, `WorkingSet = 16`, `K/WS = 0.50 -> K = 8`), multiple workflows are simultaneously inside `S1..S4` heading toward **different** branch-specific `Analyst_j` exits (`replay_concurrency.csv`):

| Policy (Predictor + Aggregation) | `W=1` (`K=8`) | `W=4` (`K=8`) | `W=8` (`K=8`) | `W=16` (`K=8`) | `W=32` (`K=8`) | `W=16` Gain vs `Markov-1` | `W=16` Rel. Miss Red. vs `Mk-1` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `LRU` | `67.64%` | `57.82%` | `62.37%` | `64.03%` | `67.75%` | `-9.14 pp` | `-34.1%` |
| `Markov-1 + V(a)` | `70.62%` | `66.65%` | `71.39%` | `73.17%` | `75.35%` | `0.00 pp` | `0.0%` |
| `Sparse-Markov-(L+1) + V(a)` | `70.61%` | `71.79%` | `74.90%` | `75.51%` | `76.67%` | `+2.34 pp` | **`+8.7%`** |
| `Cloned-HMM(c=6) + Agg-A (MinDist)` | `70.45%` | `74.49%` | `75.96%` | **`76.22%`** | `76.49%` | **`+3.05 pp`** | **`+11.4%`** |
| `Cloned-HMM(c=6) + Agg-B (SumNext)` | `67.80%` | `64.97%` | `69.41%` | `74.40%` | `77.72%` | `+1.23 pp` | `+4.6%` |
| `Cloned-HMM(c=6) + Agg-C (ProbAnyH)` | `70.27%` | `74.32%` | `75.30%` | `74.97%` | `76.27%` | `+1.80 pp` | `+6.7%` |
| `Cloned-HMM(c=6) + Agg-D (V(a))` | `70.35%` | **`74.58%`** | `75.76%` | **`76.08%`** | **`77.50%`** | **`+2.91 pp`** | **`+10.8%`** |
| `Oracle-A + Agg-D (V(a))` | `70.62%` | `71.89%` | `74.89%` | `75.46%` | `76.71%` | `+2.29 pp` | `+8.5%` |
| `Oracle-B-Belady-MIN` (Clairvoyant) | `78.32%` | `79.61%` | `80.75%` | `81.27%` | `83.21%` | `+8.10 pp` | `+30.2%` |

*(Note: Under `Agg-C`, $1 - \prod_w (1 - F_{w,H}(a))$ is valid only under independent active workflows; when workflows are correlated, this product formula does not hold. Also notice that at `W=4..32`, `Cloned-HMM(c=6)` slightly edges out `Oracle-A` by `~0.6–2.7 pp` in request hit rate while trailing slightly in token-weighted hit rate `65.3%` vs `66.4%`, because right-censored smoothing assigns nonzero retention tie-breaking to `Planner_b` prefixes reused by newly arriving episodes, whereas episodic `Oracle-A` assigns exact `0` to `Planner_b`!)*

---

## 3. Component-Level Ablation: Separating Predictor vs. Eviction Scoring Rule (`W=16, K=8`)

From [`replay_component_ablation.csv`](../results/replay_component_ablation.csv) (`L=4, W=16, K=8`, 20 seeds):

| Predictor | `Agg-A (MinDist)` | `Agg-B (SumNext)` | `Agg-C (ProbAnyH)` | `Agg-D (Discounted V(a))` |
| :--- | ---: | ---: | ---: | ---: |
| `Markov-1` | `72.74%` (`tok 66.38%`) | `73.62%` (`tok 65.44%`) | `73.30%` (`tok 56.72%`) | `73.17%` (`tok 65.48%`) |
| `Sparse-Markov-(L+1)` | **`76.23%`** (`tok 67.77%`) | `74.44%` (`tok 67.33%`) | `75.10%` (`tok 60.10%`) | `75.51%` (`tok 66.56%`) |
| `Cloned-HMM(c=4)` | — | — | `~74.77%` (`tok 58.59%`) | `75.97%` (`tok 65.08%`) |
| `Cloned-HMM(c=6)` | **`76.22%`** (`tok 67.59%`) | `74.40%` (`tok 67.28%`) | `74.97%` (`tok 59.10%`) | **`76.08%`** (`tok 65.29%`) |
| `Oracle-A-Probabilistic` | **`76.23%`** (`tok 67.77%`) | `74.52%` (`tok 67.47%`) | `75.01%` (`tok 59.95%`) | `75.46%` (`tok 66.44%`) |

### Answers to the Six Key Questions of Issue 4
1. **How much extra cache benefit does the cloned model actually bring?**
   - At **`W = 1`**: `0.00 pp` request hit rate over `Markov-1` (`+1.0–1.4 pp` token-weighted at `K=8`).
   - At **`W = 4..32` concurrency (`K/WS=0.50`)**: **`+2.2 to +7.9 pp` request hit rate over `Markov-1`** (`+2.91 pp` / `10.8%` miss reduction at `W=16`), and **`+12.05 pp` over `LRU`**.
2. **Does `Markov-1` already solve most of the eviction problem?** At `W=1`, YES (`0% -> 60.1%`). At `W=4..32`, `Markov-1` gets `+9.1 pp` over `LRU`, and history-aware prediction adds a further `+2.3–3.1 pp` (`~25–35%` of the remaining realizable gap to `Oracle-A`).
3. **Can `Sparse-Markov-(L+1)` and `VOM(9)` match `Cloned-HMM` on fixed known `L`?** **YES — honestly and completely.** On fixed `L=4`, `Sparse-Markov-(L+1)` matches `Oracle-A` (`75.51%` vs `75.46%` under `V(a)`, `76.23%` vs `76.23%` under `MinDist`), tying `Cloned-HMM(c=6)`! Cloned HMM's distinct modeling advantage is NOT fixed-known-`L` accuracy, but **not needing to know `L` in advance** and generalizing across unseen repeated-tool corridor lengths (see `extrapolation_mechanism.md`).
4. **Can first-hitting distribution benefits and latent-history benefits be separated?** YES: fixing `Markov-1` and moving from `LRU` (`64.0%`) to multi-step `V(a)` (`73.2%`) yields `+9.1 pp` from **multi-step first-hitting awareness**; fixing `V(a)` and moving from `Markov-1` (`73.2%`) to `Cloned-HMM(c=6)` (`76.1%`) yields `+2.9 pp` from **latent history tracking**.
5. **Does cross-workflow discounted demand `V(a)` outperform `MinDist`?** On uniform-branch synthetic concurrency (`W=16, K=8`), `Agg-D (V(a))` (`76.08%`) and `Agg-A (MinDist)` (`76.22%`) perform nearly identically (within `0.14 pp`), while both clearly beat myopic 1-step `SumNext` (`74.40%`) and saturating `ProbAnyH` (`74.97%`, especially in token hit rate `59.1%` vs `65.3%–67.6%`). We **do NOT** claim `V(a)` is universally Belady-optimal — it is proven optimal only for **static equal-size expected discounted first-reuse utility maximization (`TopK V(a)`)**, and its dynamic advantage over `MinDist` is regime-dependent (most pronounced under skewed multi-workflow contention as in A800 `fig5-llama-1024-c64` and `nat-peer-qwen3-c32`).
6. **Does Brier improvement translate to cache hit rate and real latency?** Under concurrency (`W >= 4`), yes (`Brier 0.75 -> 0.188` translates to `+2.9 pp` synthetic hit rate, consistent with real A800 80GB `nat-qwen3-b4-4096-64` where `hmm-std (c=4)` achieves `108.19s` vs `markov1-std (c=1)` `111.32s` and `hicache-lru` `115.58s`).
