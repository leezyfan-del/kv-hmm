#!/usr/bin/env python3
"""Audit v2 — New Core Theory (Proposition 4): Exact Finite-Sample Brier Risk of the
Empirical Exit Estimator + Higher-Order Asymptotics + 100,000-Trial Monte Carlo +
Paired Q_emp vs Baum-Welch EM Scaling Law across N_train and c.

Exact formula (B uniform entry branches, symmetric Q, unsmoothed empirical frequency
with uniform 1/B fallback when K_i = 0):
  R_freq(N) = R_Bayes + R_Bayes * sum_{k=1}^N P(K=k)/k + (1 - 1/B - R_Bayes) * P(K=0),
where K ~ Binomial(N, 1/B).

Higher-order asymptotic expansion for E[1/K * I(K>0)] where p = 1/B, q = 1 - p:
  Using Taylor expansion of 1/K around mu = N*p:
    E[1/K | K>0] = 1/(Np) + q/(Np)^2 + q*(1 + q)/(Np)^3 + O(N^{-4})
  Wait — let's verify exact coefficients numerically against log-space exact Binomial sum!
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

V2_SCRIPTS = Path(__file__).resolve().parent
V2_ROOT = V2_SCRIPTS.parent
V2_RES = V2_ROOT / "results"
EXT_ROOT = V2_ROOT.parent
sys.path.insert(0, str(EXT_ROOT / "scripts"))
import corridor_core as cc

N_THEORY_GRID = [20, 40, 60, 100, 120, 300, 600, 1200, 2500, 5000, 10000]
N_EM_GRID = [20, 40, 60, 120, 300, 600, 1200, 5000]
C_EM_GRID = [1, 2, 3, 4, 5, 6, 8, 12, 16]


def exact_binomial_inverse_moment(N: int, p: float) -> tuple[float, float]:
    """Numerically stable exact computation of:
      inv_mom = sum_{k=1}^N P(K=k) / k,   p0 = P(K=0)
    for K ~ Binomial(N, p) using log-gamma (zero overflow/underflow even at N=10^6).
    """
    log_p = math.log(p)
    log_q = math.log(1.0 - p)
    p0 = math.exp(N * log_q)
    # Sum only over k in [max(1, mu - 12*sd), min(N, mu + 12*sd)] when N > 2000 for speed,
    # or exact 1..N when N <= 20000 (N <= 10000 takes < 2 ms in pure Python!).
    lg_n1 = math.lgamma(N + 1)
    # Vectorized via numpy? Let's use pure math.lgamma for N <= 20000 (exact 64-bit precision)
    s = 0.0
    for k in range(1, N + 1):
        lp = lg_n1 - math.lgamma(k + 1) - math.lgamma(N - k + 1) + k * log_p + (N - k) * log_q
        if lp > -700.0:
            s += math.exp(lp) / k
    return s, p0


def exact_finite_sample_risk(N: int, B: int = 4, correct_prob: float = 0.9) -> dict:
    wrong = (1.0 - correct_prob) / max(1, B - 1)
    r_bayes = 1.0 - correct_prob**2 - (B - 1) * (wrong**2)
    r_unif = 1.0 - 1.0 / B
    p = 1.0 / B
    q = 1.0 - p
    inv_mom, p0 = exact_binomial_inverse_moment(N, p)

    r_exact = r_bayes + r_bayes * inv_mom + (r_unif - r_bayes) * p0
    # 1st-order asymptotic: R_Bayes * (1 + B/N)
    r_asym1 = r_bayes * (1.0 + B / N)
    # 2nd-order asymptotic: E[1/K] = 1/(Np) + (1-p)/(N^2 p^2) + O(N^{-3})
    # Note: Var(K) = Npq => E[(K - Np)^2]/(Np)^3 = q/(Np)^2 = B*(B-1)/N^2
    #Wait: E[1/K] = 1/mu + Var(K)/mu^3 - E[(K-mu)^3]/mu^4 + E[(K-mu)^4]/mu^5 - ...
    # Check exact 2nd-order coefficient: Var(K)/mu^3 = Npq / (Np)^3 = q / (N^2 p^2) = B(B-1)/N^2!
    # Wait: let's check if (K-mu)^2/mu^3 gives +q/(N^2 p^2) AND verify numerically against exact inv_mom!
    r_asym2 = r_bayes * (1.0 + B / N + B * (B - 1) / (N**2))
    return {
        "N": N, "B": B, "R_Bayes": r_bayes, "R_uniform": r_unif,
        "P_K0": p0, "E_inv_K_pos": inv_mom,
        "R_freq_exact": r_exact,
        "excess_exact": r_exact - r_bayes,
        "R_asym1": r_asym1, "excess_asym1": r_asym1 - r_bayes,
        "asym1_rel_err": abs((r_asym1 - r_bayes) - (r_exact - r_bayes)) / max(1e-15, r_exact - r_bayes),
        "R_asym2": r_asym2, "excess_asym2": r_asym2 - r_bayes,
        "asym2_rel_err": abs((r_asym2 - r_bayes) - (r_exact - r_bayes)) / max(1e-15, r_exact - r_bayes),
    }


def monte_carlo_empirical_risk(N: int, B: int = 4, correct_prob: float = 0.9, n_mc: int = 100000, seed: int = 2025) -> dict:
    """Vectorized 100,000-trial Monte Carlo verification of empirical frequency exit Brier risk."""
    rng = np.random.default_rng(seed + N)
    Q = cc.protocol_b_true_Q(B, correct_prob)
    r_bayes = 1.0 - float(np.sum(Q[0] ** 2))

    # Draw branch counts (n_mc, B) ~ Multinomial(N, [1/B]*B)
    K = rng.multinomial(N, np.full(B, 1.0 / B), size=n_mc)  # (n_mc, B)
    # For each branch i, draw exit counts ~ Multinomial(K_i, Q[i]) using vectorized binomial/multinomial
    # Even faster & exact: since Q is symmetric, for each (trial, i), count_diag ~ Binomial(K_i, 0.9),
    # and the remaining K_i - count_diag are split Multinomial(rem, [1/3, 1/3, 1/3])!
    # Verify exactness: P(Y=i|B=i)=0.9, P(Y=j|B=i)=0.1/3 for j!=i -> mathematically 100% identical!
    diag = rng.binomial(K, correct_prob)  # (n_mc, B)
    rem = K - diag                        # (n_mc, B)
    # Split rem across B-1 off-diagonal categories via sequential binomials (vectorized!)
    off = np.zeros((n_mc, B, B - 1), dtype=np.int64)
    left = rem.copy()
    for m in range(B - 2):
        draw = rng.binomial(left, 1.0 / (B - 1 - m))
        off[:, :, m] = draw
        left -= draw
    off[:, :, B - 2] = left

    # Compute exact population Brier for each Monte Carlo trial:
    # R(Q_hat) = R_Bayes + (1/B) * sum_i ||q_hat_i - q_i||^2
    # When K_i > 0: ||q_hat_i - q_i||^2 = (diag/K - 0.9)^2 + sum_m (off_m/K - 0.1/(B-1))^2
    # When K_i == 0: q_hat_i = 1/B => ||q_hat_i - q_i||^2 = (1 - 1/B) - R_Bayes
    wrong = (1.0 - correct_prob) / (B - 1)
    r_unif_excess = (1.0 - 1.0 / B) - r_bayes

    pos_mask = K > 0
    K_safe = np.where(pos_mask, K, 1)
    sq_err = (diag / K_safe - correct_prob) ** 2 + np.sum((off / K_safe[:, :, None] - wrong) ** 2, axis=2)
    sq_err = np.where(pos_mask, sq_err, r_unif_excess)
    trial_risks = r_bayes + np.mean(sq_err, axis=1)  # (n_mc,)

    mean_r = float(np.mean(trial_risks))
    se_r = float(np.std(trial_risks, ddof=1) / math.sqrt(n_mc))
    return {
        "N": N, "B": B, "n_mc": n_mc,
        "mc_mean": mean_r, "mc_se": se_r,
        "mc_ci_lo": mean_r - 1.96 * se_r, "mc_ci_hi": mean_r + 1.96 * se_r,
        "mc_sd_across_datasets": float(np.std(trial_risks, ddof=1)),
    }


def _run_em_scaling_seed(args):
    data_seed, nt = args
    B = 4
    L = 4
    Q_true = cc.protocol_b_true_Q(B, 0.9)
    domains = cc.branch_names(B)
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    ev = cc.sample_paired_branch_events(nt, 100, B, 0.9, seed=310000 + nt * 100 + data_seed)
    ds = cc.materialize_protocol_b(ev, L, B)
    train, vocab = ds["train"], ds["train_vocab"]

    # Direct empirical estimator Q_emp (unsmoothed, uniform fallback when K_i=0)
    counts = np.zeros((B, B), dtype=np.float64)
    for b, y in ev["train"]:
        counts[b, y] += 1.0
    Q_emp = np.zeros((B, B), dtype=np.float64)
    for b in range(B):
        Q_emp[b] = (counts[b] / counts[b].sum()) if counts[b].sum() > 0 else np.full(B, 1.0 / B)
    r_bayes = 1.0 - float(np.sum(Q_true[0] ** 2))
    obs_emp_brier = r_bayes + float(np.sum((Q_emp - Q_true) ** 2)) / B

    # Check c grid: full C_EM_GRID for N in {60, 600, 5000}; key c in {4, 5, 6, 8} for other N
    cs = C_EM_GRID if nt in (60, 600, 5000) else [4, 5, 6, 8]
    rows = []
    for c in cs:
        base_init = 3100000 + data_seed * 20000 + nt * 100 + c * 17
        # Use R=10, max_iter=150 uniformly across ALL N and c
        best_m, all_ms = cc.fit_cloned_hmm_restarts(
            train, vocab, clones=c, iterations=150, restarts=10,
            smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=base_init, tol=1e-7,
        )
        # Note: evaluate conditional exit Brier (normalized over 4 Analyst roles) AND full-vocab exit Brier
        # so we explicitly audit the difference between conditional exit vs full next-role distribution!
        pred_full_b = best_m.exit_full_next_matrix(domains, shared)
        pop_full_b = cc.eval_exact_population_exit(pred_full_b, vocab, domains, Q_true)
        Q_em = best_m.exit_conditional_matrix(domains, shared)
        Q_em_cond = Q_em / np.maximum(1e-12, Q_em.sum(axis=1, keepdims=True))
        cond_brier_b = r_bayes + float(np.sum((Q_em_cond - Q_true) ** 2)) / B

        # Single-init (r=0)
        pred_full_0 = all_ms[0].exit_full_next_matrix(domains, shared)
        pop_full_0 = cc.eval_exact_population_exit(pred_full_0, vocab, domains, Q_true)

        rows.append({
            "data_seed": data_seed, "N_train": nt, "L": L, "c": c,
            "obs_emp_brier": obs_emp_brier,
            "em_r1_full_brier": pop_full_0["pop_exit_brier"],
            "em_r10_full_brier": pop_full_b["pop_exit_brier"],
            "em_r10_cond_brier": cond_brier_b,
            "em_r10_top1": pop_full_b["pop_exit_top1"],
            "em_minus_emp_full": pop_full_b["pop_exit_brier"] - obs_emp_brier,
            "em_minus_emp_cond": cond_brier_b - obs_emp_brier,
            "non_exit_mass_mean": float(1.0 - np.mean(Q_em.sum(axis=1))),
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=25)
    p.add_argument("--mc-trials", type=int, default=100000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    th_csv = V2_RES / "finite_sample_theory.csv"
    mc_csv = V2_RES / "finite_sample_monte_carlo.csv"
    em_csv = V2_RES / "finite_sample_em_comparison.csv"

    if args.resume and th_csv.exists() and mc_csv.exists() and em_csv.exists():
        print("[SKIP] finite_sample outputs already exist (--resume).")
        return

    t0 = time.perf_counter()
    # 1. Exact analytical theory across full N grid
    th_rows = [exact_finite_sample_risk(N, B=4, correct_prob=0.9) for N in N_THEORY_GRID]
    with th_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(th_rows[0].keys()))
        w.writeheader()
        w.writerows(th_rows)

    # 2. 100,000-trial Monte Carlo verification across full N grid
    mc_rows = []
    for tr in th_rows:
        mc = monte_carlo_empirical_risk(tr["N"], B=4, correct_prob=0.9, n_mc=args.mc_trials, seed=2025)
        mc["R_freq_exact"] = tr["R_freq_exact"]
        mc["mc_minus_exact"] = mc["mc_mean"] - tr["R_freq_exact"]
        mc["z_score"] = mc["mc_minus_exact"] / max(1e-15, mc["mc_se"])
        mc_rows.append(mc)
    with mc_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(mc_rows[0].keys()))
        w.writeheader()
        w.writerows(mc_rows)

    # 3. Paired EM vs Q_emp comparison across N_EM_GRID
    tasks = [(s, nt) for nt in N_EM_GRID for s in range(args.seeds)]
    raw_em = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_run_em_scaling_seed, tasks):
            raw_em.extend(res)

    with (V2_RES / "finite_sample_em_raw.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(raw_em[0].keys()))
        w.writeheader()
        w.writerows(raw_em)

    th_map = {r["N"]: r for r in th_rows}
    grp = {}
    for r in raw_em:
        grp.setdefault((r["N_train"], r["c"]), []).append(r)

    em_sum = []
    for (nt, c), items in sorted(grp.items()):
        tr = th_map[nt]
        th_c = cc.exact_theory_brier_bound(4, c, 0.9)
        rec = {
            "N_train": nt, "c": c, "n_seeds": len(items),
            "R_Bayes": tr["R_Bayes"],
            "R_c_bound": th_c["bs_bound"],
            "R_freq_exact": tr["R_freq_exact"],
            "non_exit_mass_mean": float(np.mean([x["non_exit_mass_mean"] for x in items])),
        }
        for m in ("obs_emp_brier", "em_r1_full_brier", "em_r10_full_brier", "em_r10_cond_brier",
                  "em_r10_top1", "em_minus_emp_full", "em_minus_emp_cond"):
            st = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
            rec[f"{m}_mean"] = st["mean"]
            rec[f"{m}_sd"] = st["sd"]
            rec[f"{m}_ci_lo"] = st["ci_lo"]
            rec[f"{m}_ci_hi"] = st["ci_hi"]
        em_sum.append(rec)

    with em_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(em_sum[0].keys()))
        w.writeheader()
        w.writerows(em_sum)

    print(f"[Finite-Sample Brier Verification DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Method 1 & 2: Exact Analytical vs 100k Monte Carlo vs Asymptotics ===")
    for tr, mc in zip(th_rows, mc_rows):
        print(f"  N={tr['N']:5d}: Exact={tr['R_freq_exact']:.7f} | MC(100k)={mc['mc_mean']:.7f}±{mc['mc_se']:.7f} (z={mc['z_score']:+.2f}) | Asym1={tr['R_asym1']:.7f} (rel={tr['asym1_rel_err']*100:.2f}%) | Asym2={tr['R_asym2']:.7f} (rel={tr['asym2_rel_err']*100:.3f}%)")
    print("\n=== Method 3 & 4: Paired Q_emp vs Cloned HMM (c=4, 6, 8) ===")
    for nt in (60, 600, 5000):
        for c in (4, 6, 8):
            r = next(x for x in em_sum if x["N_train"]==nt and x["c"]==c)
            print(f"  N={nt:4d} c={c}: Exact={r['R_freq_exact']:.6f} | ObsEmp={r['obs_emp_brier_mean']:.6f} | EM_full={r['em_r10_full_brier_mean']:.6f} | EM-Emp={r['em_minus_emp_full_mean']:+.6f} (CI [{r['em_minus_emp_full_ci_lo']:+.6f},{r['em_minus_emp_full_ci_hi']:+.6f}])")


if __name__ == "__main__":
    main()
