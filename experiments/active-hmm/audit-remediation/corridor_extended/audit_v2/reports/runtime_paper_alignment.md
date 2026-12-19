# Runtime vs. Paper Model Alignment & Dwell-Time Consistency Audit (Issue 5)

**Artifact Provenance:**
- 24-field code-level model comparison: [`audit_v2/results/runtime_model_comparison.csv`](../results/runtime_model_comparison.csv)
- A800 80GB provenance audit: [`audit_v2/results/a800_provenance_audit.json`](../results/a800_provenance_audit.json)
- 3-model dwell-time consistency experiment: [`audit_v2/results/dwell_consistency_v2.csv`](../results/dwell_consistency_v2.csv)
- Fixed-$\lambda=0.98$ shrinkage analysis: [`audit_v2/results/fixed_lambda_shrinkage.json`](../results/fixed_lambda_shrinkage.json)
- Reproduction script: [`audit_v2/scripts/audit_runtime_alignment.py`](../scripts/audit_runtime_alignment.py)

---

## 1. Code-Level Alignment of Models A, B, and C (`runtime_model_comparison.csv`)

Auditing production runtime `/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/{agent_policy.py, cache_policy.py}` against `corridor_extended/scripts/corridor_core.py` reveals **exact algorithmic parity in Bayesian filtering, Baum-Welch EM updates, and static first-hitting recursion**, alongside **five critical operational differences** that must be explicitly disclosed in the paper:

| Dimension | Model A (Original Runtime — A800 System) | Model B (Round-1 Corridor Study) | Model C (Recommended Improved Model — Standalone Verified) |
| :--- | :--- | :--- | :--- |
| **Core Latent Model** | `AgentDistanceHMM` (Cloned HMM) + `AgentReusePlanner` post-hoc dwell override | `ClonedHMM` (pure static Cloned HMM) | `ClonedHMM` + optional self-consistent augmented-state `(s, d)` dwell rollout |
| **Initialization** | Deterministic predecessor bucket (`predecessor_det`, `agent_policy.py:L65-79`) | Random per-row `Dirichlet(1.0)` | Random per-row `Dirichlet(1.0)` |
| **Restarts & Iters** | `R = 1`, `iterations = 25` (`train_and_select.py:L191`), `smoothing = 0.1` | `R = 10` (or `15`), `max_iter = 150` (or `200`), `smoothing = 0.05` | `R = 10`, `max_iter = 150`, `tol = 1e-8`, select by train LL |
| **Clone Selection** | `c in {1, 2, 4}` selected by held-out val LL (`c=1` PEER, `c=2` Fig5-c64, `c=4` FinQA-b4) | Ablated `c in {1..16}` | Recommended mild over-parameterization `c > B` (e.g., `c = 6` or `8` for `B = 4`) |
| **Dwell / Multi-Step Table** | Post-hoc step-1 override + clamped static table (`cdf[1:] = max(cdf[1:], cdf[0])`, `L419-424`) | Static `F_h = T(E + (1-E)*F_{h-1})` | Exact static `F_h` (fixed HMM) or augmented `(s, d)` recursion (eliminates multi-step drift) |

*(All 24 audited fields — including `H=12`, `gamma=0.75`, `SOJOURN_DECAY=0.98`, `ONLINE_DECAY=0.985`, `boundary_confirmations=3`, and exact SHA-256 hashes — are recorded in [`runtime_model_comparison.csv`](../results/runtime_model_comparison.csv).)*

---

## 2. Exact Provenance of Prior 1× A800 80GB Experiments (`a800_provenance_audit.json`)

Inspecting `origin/a800-results` (`commit 5b834b5`) directly establishes **which exact model ran each prior A800 experiment**. **None of the prior A800 end-to-end runs used Dirichlet multi-restart or `c=6/8` over-parameterization** — we MUST NOT attribute Model C's synthetic corridor optimization gains to previously collected A800 latencies!

| Prior A800 Experiment Suite | Verification Status | Exact Model Version Used | Direct Evidence |
| :--- | :--- | :--- | :--- |
| **8B Audit-Remediation Suites** (`nat-peer-qwen3-c32`, `nat-qwen3-b4-4096-64`, `nat-qwen3-b4-8192-32`, `fig5-llama-1024-c64`) | **VERIFIED** | **Model A** (`predecessor_det`, `R=1`, `iters=25`, `smoothing=0.1`, post-hoc dwell) | `train_and_select.py:L190-191`; `models/*/agent_hmm.json`: `c=1` (`nat-peer`), `c=4` (`b4-4096-64`, `b4-8192-32`), `c=2` (`fig5-c64/measured/model.json`) |
| **32B Qwen2.5 A800 Suites** (`fig4-*`, `fig5-qwen-1024-c10`, `fig5-qwen-512-c20`) | **VERIFIED_PARTIAL** | **Model A** (`run_qwen_fig5_h100.py` loads `fig4/training/b{1,2}.model.json` or calls `AgentDistanceHMM.fit`) | `summary.json` files committed in `results/a800/*`; however, `fig5-qwen-*/model.json` files were not committed to git -> exact `c` for `fig5-qwen` marked **unverified from model JSON alone** |
| **HiCache-LRU (6 Suites)** | **VERIFIED** | **No HMM** (SGLang `--enable-hierarchical-cache` default LRU) | `extra_baselines_summary.json` & `EXTRA_BASELINES_REPORT.md` |
| **Repaired / Patched KVFlow (4 High-Concurrency Suites)** | **VERIFIED** | **No HMM** (`runtime/kvflow-repaired-baseline`: server crash/OOM fixes, original KVFlow graph step-distance policy) | `PAPER_STATS_SUMMARY.md` & `runs/*/kvflow-repaired-std` |
| **Online Markov-1 Control** (`nat-peer-qwen3-c32`, `nat-qwen3-b4-4096-64`) | **VERIFIED** | **Model A with `c=1`** (1-step Markov + runtime online adaptation) | `extra_baselines_summary.json`; note `nat-peer` already chose `c=1` so `markov1-std` (`10.314s`) ≈ `hmm-std` (`10.360s`), whereas on aliased `b4-4096-64`, `hmm-std` (`c=4`, `108.19s`) beats `markov1-std` (`111.32s`) |
| **3-Mechanism Admission Ablation** (`nat-qwen3-b4-4096-64`, `nat-peer-qwen3-c32`) | **VERIFIED** | **Model A** (same `models/*/agent_hmm.json`, toggling `--disable-prefetch` & `--hmm-cache-keep-tails`) | `run_ablation_and_raw_check.py:L52-69` & `ablation_results.json` |

---

## 3. Three-Model Dwell-Time Consistency Verification (`dwell_consistency_v2.csv`)

We evaluated a non-geometric dwell-time workflow `Start -> Tool^D -> End` with $P(D=1)=0.05,\;P(D=2)=0.10,\;P(D=3)=0.70,\;P(D=4)=0.15$ across:
- **Model A (`Fixed-Cloned-HMM`)**: Static offline HMM (`T` and `F_h` fixed; forces geometric dwell when `c=1`).
- **Model B (`Runtime-PostHoc-Step1`)**: Exact replica of `AgentReusePlanner._apply_hsmm_and_online` (`cdf[0]` overridden by online dwell hazard, `cdf[1:] = max(cdf[1:], cdf[0])`).
- **Model C (`Augmented-State-(s, d)-HSMM`)**: Self-consistent augmented state $(s, d) \in \{0..S-1\}\times\{1..16\}$:
  - Same-role transition increments $d \to \min(D_{\max}, d+1)$ with proportional clone allocation `T[s, s'] * p_stay(a, d) / sum_{u in S_a} T[s, u]`.
  - Cross-role transition resets $d \to 1$ with proportional allocation `T[s, u] * (1 - p_stay(a, d)) / sum_{v not in S_a} T[s, v]`.
  - Online dwell counts are **frozen** at query time $t$ during multi-step rollout ($h=1..H$).
  - Tail beyond $D_{\max}=16$ uses stationary hazard $p_{\text{stay}}(a, D_{\max})$ (geometric tail).

| Dwell $d$ | True $P(\Delta_{\text{End}}=1)$ | Model A (`Fixed HMM`, `c=1`) `step1 / h2 / CDF_MAE` | Model B (`Runtime Post-Hoc`) `step1 / h2 / CDF_MAE` | **Model C (`Augmented (s,d)`) `step1 / h2 / CDF_MAE`** |
| ---: | ---: | :--- | :--- | :--- |
| `d=1` | `0.0500` (`h2=0.1500`) | `0.3425 / 0.5676 / 0.2058` | `0.1325 / 0.5676 / 0.1708` | **`0.1325 / 0.2658 / 0.0655`** (**3.1× lower MAE**) |
| `d=2` | `0.1053` (`h2=0.8421`) | `0.3425 / 0.5676 / 0.1978` | `0.1537 / 0.5676 / 0.1663` | **`0.1537 / 0.7223 / 0.0507`** (**3.9× lower MAE**) |
| `d=3` | `0.8235` (`h2=1.0000`) | `0.3425 / 0.5676 / 0.2647` | `0.6718 / 0.6718 / 0.1925` | **`0.6718 / 0.9325 / 0.0541`** (**4.9× lower MAE**) |
| `d=4` | `1.0000` (`h2=1.0000`) | `0.3425 / 0.5676 / 0.2941` | `0.7943 / 0.7943 / 0.1680` | **`0.7943 / 0.8647 / 0.0920`** (**3.2× lower MAE**) |

- **PMF normalization & CDF monotonicity:** All 3 models satisfy `cdf_monotonicity_max_violation = 0.0` and `pmf_min >= 0` (Model B preserves monotonicity via clamping `max(cdf[1:], cdf[0])`, NOT via Markov consistency!).
- **Multi-step discrepancy exposed:** At `d=1, 2`, Model B fixes step-1 (`0.1325`, `0.1537`), yet its `h=2` CDF stays stuck at the stale static value `0.5676` (error `0.418` at `d=1`, `0.275` at `d=2`), whereas Model C propagates the duration-dependent hazard consistently across all horizons, cutting `CDF_MAE` by **~3×–5×**!

---

## 4. Correction of Fixed-$\lambda = 0.98$ Online Shrinkage Analysis (`fixed_lambda_shrinkage.json`)

In `AgentReusePlanner._apply_hsmm_and_online` (`L315-319`), fixed exponential decay `SOJOURN_DECAY = 0.98` caps the effective sample size at $N_\infty = \frac{1}{1 - \lambda} = 50$.
- **Why the earlier limit statement $\hat{p} \to 0.3 p_0 + 0.7 p_{\text{true}}$ is mathematically incorrect under fixed $\lambda = 0.98$:**
  - That deterministic point limit holds ONLY if $N_t \to \infty$ (i.e. NO fixed forgetting, $\lambda = 1$) and empirical proportions converge a.s. to $p_{\text{true}}$.
  - Under **fixed $\lambda = 0.98$**, $S_t = \sum_{k=0}^{t-1}\lambda^k X_{t-k}$ converges **in distribution** to a non-degenerate stationary random variable — it does **NOT** converge to a constant!
- **Exact Steady-State Behavior (verified by 50,000 Monte Carlo trials at $p_0=0.70, p_{\text{true}}=0.20$):**
  - Steady-state weights: $w_{\text{true}} = 0.7 \cdot \frac{50}{50.5} = 0.693069$, $w_{p_0} = 0.306931$.
  - Steady-state mean: $\mathbb{E}[\hat{p}_\infty] = 0.306931 p_0 + 0.693069 p_{\text{true}} = \mathbf{0.353465}$ (MC 50k: `0.353430`, diff `3.5e-5`).
  - Persistent steady-state bias: $+0.306931(p_0 - p_{\text{true}}) = +0.153465$.
  - Persistent steady-state SD: $0.7 \cdot \frac{1}{50.5}\sqrt{\frac{p_{\text{true}}(1-p_{\text{true}})}{1-\lambda^2}} = \mathbf{0.027862}$ (MC 50k: `0.028033`, diff `1.7e-4`).
  - **Drift responsiveness:** Following an abrupt regime shift ($p_{\text{true}}: 0.90 \to 0.20$), exponential decay achieves a **half-life of $\ln(2)/|\ln 0.98| = 34.31$ observations**, deliberately trading asymptotic point consistency for bounded-window drift adaptation and low-sample variance control.

---

## 5. Mandatory Paper Model Naming Recommendation

Because the deployed SGLang runtime (`agent_policy.py`) fits a **Cloned HMM** offline and applies **post-hoc online dwell-time hazard overriding** (rather than explicit joint semi-Markov posterior filtering over $(z_t, d_t)$), **the paper MUST rename the deployed model from `Cloned HSMM` to:**

> **`Cloned HMM with Online Dwell-Time Adaptation`**

*(Only if the standalone augmented-state `(s, d)` reference model is integrated and re-benchmarked end-to-end on SGLang should the full system be described as an explicit semi-Markov / Cloned HSMM model.)*
