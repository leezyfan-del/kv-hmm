# Reproducibility & Verification Manifest (Audit v2)

## 1. Software & Hardware Environment
- **Host OS:** Linux (`x86_64`), 12 CPU cores (all `audit_v2` experiments executed strictly on CPU; zero GPU interference).
- **Python Interpreter:** `/root/miniconda3/bin/python3` (Python `3.12.3`)
- **Core Packages:** `numpy 2.3.2`, `matplotlib 3.10.5` (no `scipy` / `pandas` required).
- **LaTeX Compiler Status:** `NO_TEX_COMPILER` (`pdflatex` / `xelatex` / `lualatex` not installed in container). All LaTeX deliverables (`corrected_paper_section.tex` and `corrected_paper_tables.tex`) were verified with an automated Python structural validator checking balanced braces, `\begin{...}/\end{...}` nesting, `\label{}/\ref{}` cross-references, math delimiters, and `tabular` column alignment.
- **Git Provenance:**
  - Repository `/root/autodl-tmp/kv-hmm-upload`: local `HEAD` checked + remote `origin/a800-results` (`commit 5b834b5a3d73f28e7042bf1b7e0bb93b0203978d`) audited read-only.
  - Runtime source `/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/`: `agent_policy.py` (`sha256:aa8a15ad6d88008f`), `cache_policy.py` (`sha256:39eaa28a4a030c88`) — untouched.
  - Round-1 `corridor_extended/{scripts,results,figures,reports}` — 100% preserved untouched.

---

## 2. One-Command Turnkey Reproduction

All scripts support `--resume` (skip already-completed outputs) and deterministic seed management separating dataset seeds from EM initialization seeds:

```bash
cd /root/autodl-tmp/kv-hmm-upload/experiments/active-hmm/audit-remediation/corridor_extended
bash audit_v2/run_audit_v2.sh --workers 8
```

### Per-Script Runtime & Seed Manifest

| Script | Exact Command | Seeds / Trials | Measured Runtime | Primary Outputs |
| :--- | :--- | :--- | ---: | :--- |
| `audit_result_consistency.py` | `python3 audit_v2/scripts/audit_result_consistency.py --seeds 30 --workers 10` | 30 paired seeds | `130.3 s` | `claim_map.csv`, `reconciled_results.csv`, `raw_per_seed_results.csv` |
| `audit_first_hitting.py` | `python3 audit_v2/scripts/audit_first_hitting.py --seeds 20 --workers 4` | 20 paired seeds | `86.6 s` | `first_hitting_trace.csv`, `first_hitting_by_target.csv`, `first_hitting_by_horizon.csv`, `first_hitting_complexity.json` |
| `verify_finite_sample_brier.py` | `python3 audit_v2/scripts/verify_finite_sample_brier.py --seeds 25 --mc-trials 100000 --workers 6` | 100k MC + 25 EM seeds | `371.7 s` | `finite_sample_theory.csv`, `finite_sample_monte_carlo.csv`, `finite_sample_em_comparison.csv`, `finite_sample_em_raw.csv` |
| `diagnose_em_optimization.py` | `python3 audit_v2/scripts/diagnose_em_optimization.py --seeds 25 --workers 6` | 25 paired seeds | `153.2 s` | `empirical_optimization_gap.csv`, `empirical_optimization_gap_raw.csv`, `c4_mechanistic_cases.json` |
| `audit_extrapolation.py` | `python3 audit_v2/scripts/audit_extrapolation.py --seeds 20 --workers 10` | 20 paired seeds (5 spectral) | `304.5 s` | `context_coverage.csv`, `backoff_diagnostics.csv`, `mixed_length_strong_baselines.csv`, `odd_even_parity_audit.json` |
| `eval_strong_baseline_replay.py` | `python3 audit_v2/scripts/eval_strong_baseline_replay.py --seeds 20 --n-train 600 --n-test-ep 120 --workers 4` | 20 paired seeds × 11 policies × 5 $W$ | `128.2 s` | `replay_by_L_K.csv`, `replay_strong_baselines.csv`, `replay_concurrency.csv`, `replay_component_ablation.csv` |
| `audit_runtime_alignment.py` | `python3 audit_v2/scripts/audit_runtime_alignment.py` | 50k MC shrinkage + 3-model dwell | `1.9 s` | `runtime_model_comparison.csv`, `dwell_consistency_v2.csv`, `a800_provenance_audit.json`, `fixed_lambda_shrinkage.json` |
| `plot_audit_figures.py` | `python3 audit_v2/scripts/plot_audit_figures.py` | All 6 figures | `~4.0 s` | `figures/fig{A..F}_*.{pdf,png}` + `figures/plot_data/fig{A..F}_*.csv` |

---

## 3. Summary of Key Revisions vs. Round 1 (`corridor_extended/`)
1. **Unified single source of truth** (`reconciled_results.csv`) eliminating the 4-way `c=4, N=600` budget/seed spread, plus strict `tol=0` equal-actual-iteration budget control.
2. **Proposition 1–3 mathematical repairs + new Proposition 4** (finite-sample empirical Brier risk verified by 100k Monte Carlo & exact cross-term identity).
3. **Exact count-scaled full-trajectory MAP-EM gap** and saved `c=4` clone-collision mechanistic cases (`min_pair_post_l1 = 0.0154`, `eff_rank = 2.99`, `-113.4` nats plateau).
4. **Markov-9 extrapolation backoff diagnosis** (`eff_order=4.0`, `retain_branch=0%`) + strong baselines (`RLE-Markov`, `Last-Distinct`, `Last-NonShared`) + direct spectral proof (`±0.78` eigenvalues) of odd-to-even parity collapse.
5. **First-hitting time-index disambiguation** (`post_Bi t=0` vs `post_S1 t=1`), three target-set metrics (A/B/C), and corrected $O(H S^2 |\mathcal{A}|)$ precomputation complexity.
6. **11-policy single-stream & concurrent (`W=1..32`) synthetic replay** separating `Markov-1` (`W=1` sufficient) from concurrent history-aware gains (`+2.9 pp` at `W=16`), plus full Model A vs. Model C runtime alignment and rename to **`Cloned HMM with Online Dwell-Time Adaptation`**.
