#!/usr/bin/env python3
"""Audit v2 — Issue 1: Reconcile all B=4, L=4, c=4, N=600/5000 discrepancies,
build claim_map.csv tracing every round-1 number to exact script/config/seeds,
run a unified strictly-paired reconciled benchmark (30 seeds, c in {4,5,6,8},
N_train in {60,600,5000}, R=10, max_iter=150), and run the 3-way Equal-Budget
Control (Equal max-iter, Equal ACTUAL EM iters with tol=0, Equal wall-clock).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

V2_SCRIPTS = Path(__file__).resolve().parent
V2_ROOT = V2_SCRIPTS.parent
V2_RES = V2_ROOT / "results"
EXT_ROOT = V2_ROOT.parent
EXT_RES = EXT_ROOT / "results"
EXT_REP = EXT_ROOT / "reports"
sys.path.insert(0, str(EXT_ROOT / "scripts"))
import corridor_core as cc


def find_line_no(path: Path, needle: str) -> str:
    if not path.is_file():
        return "N/A"
    hits = [str(i + 1) for i, line in enumerate(path.read_text().splitlines()) if needle in line]
    return ",".join(hits[:4]) if hits else "N/A"


def build_claim_map() -> list[dict]:
    """Trace every divergent Round-1 B=4, L=4, c=4, N=600/5000 number to its exact origin."""
    def load_csv(p):
        with p.open() as f:
            return list(csv.DictReader(f))

    e1 = load_csv(EXT_RES / "exp1_summary.csv")
    e2 = load_csv(EXT_RES / "exp2_clone_summary.csv")
    e3r = load_csv(EXT_RES / "exp3_restarts_summary.csv")
    e3b = load_csv(EXT_RES / "exp3_budget_summary.csv")
    th = load_csv(EXT_RES / "theory_brier_curves.csv")

    r_e1 = next(x for x in e1 if x["protocol"]=="B" and int(x["n_train"])==600 and int(x["L"])==4 and x["model"]=="Cloned-HMM(c=4,R=10)")
    r_e2 = next(x for x in e2 if int(x["n_train"])==600 and int(x["L"])==4 and int(x["c"])==4)
    r_e3_r10 = next(x for x in e3r if int(x["L"])==4 and int(x["n_train"])==600 and x["init_mode"]=="dirichlet_1.0" and int(x["R"])==10 and x["selection"]=="train_ll")
    r_e3_r20_tr = next(x for x in e3r if int(x["L"])==4 and int(x["n_train"])==600 and x["init_mode"]=="dirichlet_1.0" and int(x["R"])==20 and x["selection"]=="train_ll")
    r_e3_r20_va = next(x for x in e3r if int(x["L"])==4 and int(x["n_train"])==600 and x["init_mode"]=="dirichlet_1.0" and int(x["R"])==20 and x["selection"]=="val_ll")
    r_e3b_10 = next(x for x in e3b if int(x["L"])==4 and int(x["n_train"])==600 and x["budget"]=="10x150")
    r_e3b_1 = next(x for x in e3b if int(x["L"])==4 and int(x["n_train"])==600 and x["budget"]=="1x1500")
    r_th4 = next(x for x in th if int(x["c"])==4)
    r_th8 = next(x for x in th if int(x["c"])==8)

    base_fields = {
        "protocol": "B (uniform entry, symmetric 0.9 / 0.0333 noise)",
        "data_generator": "corridor_core.materialize_protocol_b",
        "topology": "distinct_tools (SharedTool_1..L)",
        "branch_count": 4,
        "corridor_length": 4,
        "init_strategy": "dirichlet_1.0",
        "dirichlet_concentration": 1.0,
        "pseudocount": "0.05 / (|A|*c)",
        "train_ll_definition": "exact full-sequence sum_n log P(O^(n)_{0:T-1}|theta)",
        "prediction_target": "Corridor exit Analyst_j (pos=L)",
        "metric_type": "exact_population",
    }

    claims = [
        {
            **base_fields,
            "claim_id": "C1_theory_N600_c4",
            "report_and_lines": f"theoretical_analysis.md:L{find_line_no(EXT_REP/'theoretical_analysis.md','0.2255')}; paper_ready_tables.tex:L{find_line_no(EXT_REP/'paper_ready_tables.tex','0.2255')}",
            "source_file": "results/theory_brier_curves.csv",
            "experiment_id": "verify_corridor_theory.py (Prop 3)",
            "clone_count": 4, "N_train": 600, "N_test": "exact_pop (100 dummy)",
            "data_seed_set": "72000..72019", "n_data_seeds": 20,
            "init_seed_formula": "720000+s*5000+c*100+nt+r*1009",
            "restarts": 15, "max_iter": 200, "actual_iters_mean": "not_logged_in_theory",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_th4['em_N600_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_th4['em_N600_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_th4['em_N600_brier_sd']):.4f}, CI=[{float(r_th4['em_N600_brier_ci_lo']):.4f},{float(r_th4['em_N600_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/verify_corridor_theory.py --seeds 20",
        },
        {
            **base_fields,
            "claim_id": "C2_theory_N5000_c4",
            "report_and_lines": f"theoretical_analysis.md:L{find_line_no(EXT_REP/'theoretical_analysis.md','0.2750')}; limitations.md:L{find_line_no(EXT_REP/'limitations.md','0.2750')}",
            "source_file": "results/theory_brier_curves.csv",
            "experiment_id": "verify_corridor_theory.py (Prop 3, ONLY 10 SEEDS!)",
            "clone_count": 4, "N_train": 5000, "N_test": "exact_pop (100 dummy)",
            "data_seed_set": "72000..72009", "n_data_seeds": 10,
            "init_seed_formula": "720000+s*5000+c*100+nt+r*1009",
            "restarts": 15, "max_iter": 200, "actual_iters_mean": "not_logged_in_theory",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_th4['em_N5000_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_th4['em_N5000_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_th4['em_N5000_brier_sd']):.4f}, CI=[{float(r_th4['em_N5000_brier_ci_lo']):.4f},{float(r_th4['em_N5000_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/verify_corridor_theory.py --seeds 20",
        },
        {
            **base_fields,
            "claim_id": "C3_exp1_N600_c4_R10",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','77.00%')}; limitations.md:L{find_line_no(EXT_REP/'limitations.md','77.0%')}",
            "source_file": "results/exp1_summary.csv",
            "experiment_id": "eval_corridor_extended.py (Exp 1)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "10000..10029", "n_data_seeds": 30,
            "init_seed_formula": "500000+s*10000+L*100+nt+r*1009",
            "restarts": 10, "max_iter": 150, "actual_iters_mean": "not_logged_in_exp1",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_e1['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e1['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"Top1 SD={float(r_e1['pop_exit_top1_sd'])*100:.2f}%, CI=[{float(r_e1['pop_exit_top1_ci_lo'])*100:.2f}%,{float(r_e1['pop_exit_top1_ci_hi'])*100:.2f}%]",
            "repro_cmd": "python3 scripts/eval_corridor_extended.py --seeds 30 --restarts 10 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C4_exp2_N600_c4_R10",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','0.3112')}",
            "source_file": "results/exp2_clone_summary.csv",
            "experiment_id": "eval_clone_ablation.py (Exp 2)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "20000..20019", "n_data_seeds": 20,
            "init_seed_formula": "700000+s*10000+L*500+c*17+nt+r*1009",
            "restarts": 10, "max_iter": 150, "actual_iters_mean": "not_logged_in_exp2",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_e2['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e2['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_e2['pop_exit_brier_sd']):.4f}, CI=[{float(r_e2['pop_exit_brier_ci_lo']):.4f},{float(r_e2['pop_exit_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/eval_clone_ablation.py --seeds 20 --restarts 10 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C5_exp3_R10_train_ll",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','74.1%')}",
            "source_file": "results/exp3_restarts_summary.csv",
            "experiment_id": "eval_em_restarts.py (Exp 3, Init/Restart Sweep)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "40000..40029", "n_data_seeds": 30,
            "init_seed_formula": "1200000+s*20000+L*2000+3*200+nt+r*1009",
            "restarts": 10, "max_iter": 150, "actual_iters_mean": f"{float(r_e3_r10['total_iters_mean']):.1f}",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_e3_r10['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e3_r10['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_e3_r10['pop_exit_brier_sd']):.4f}, CI=[{float(r_e3_r10['pop_exit_brier_ci_lo']):.4f},{float(r_e3_r10['pop_exit_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/eval_em_restarts.py --seeds 30 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C6_exp3_R20_train_ll",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','0.2819')}; paper_ready_section.tex:L{find_line_no(EXT_REP/'paper_ready_section.tex','0.2819')}",
            "source_file": "results/exp3_restarts_summary.csv",
            "experiment_id": "eval_em_restarts.py (Exp 3, R=20 train_ll)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "40000..40029", "n_data_seeds": 30,
            "init_seed_formula": "1200000+s*20000+L*2000+3*200+nt+r*1009",
            "restarts": 20, "max_iter": 150, "actual_iters_mean": f"{float(r_e3_r20_tr['total_iters_mean']):.1f}",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_e3_r20_tr['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e3_r20_tr['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_e3_r20_tr['pop_exit_brier_sd']):.4f}, CI=[{float(r_e3_r20_tr['pop_exit_brier_ci_lo']):.4f},{float(r_e3_r20_tr['pop_exit_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/eval_em_restarts.py --seeds 30 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C7_exp3_R20_val_ll",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','0.2820')}; paper_ready_section.tex:L{find_line_no(EXT_REP/'paper_ready_section.tex','0.2820')}",
            "source_file": "results/exp3_restarts_summary.csv",
            "experiment_id": "eval_em_restarts.py (Exp 3, R=20 independent val_ll)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "40000..40029", "n_data_seeds": 30,
            "init_seed_formula": "1200000+s*20000+L*2000+3*200+nt+r*1009",
            "restarts": 20, "max_iter": 150, "actual_iters_mean": f"{float(r_e3_r20_va['total_iters_mean']):.1f}",
            "early_stopping": "tol=1e-7", "restart_selection": "val_ll (N_val=200)",
            "accuracy": f"{float(r_e3_r20_va['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e3_r20_va['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_e3_r20_va['pop_exit_brier_sd']):.4f}, CI=[{float(r_e3_r20_va['pop_exit_brier_ci_lo']):.4f},{float(r_e3_r20_va['pop_exit_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/eval_em_restarts.py --seeds 30 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C8_exp3_budget_10x150",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','10×150')}; paper_ready_tables.tex:L{find_line_no(EXT_REP/'paper_ready_tables.tex','10\\times 150')}",
            "source_file": "results/exp3_budget_summary.csv",
            "experiment_id": "eval_em_restarts.py (Exp 3, Budget 10x150, tol=1e-8!)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "40000..40029", "n_data_seeds": 30,
            "init_seed_formula": "1900000+s*10000+2*500+nt+r*1009",
            "restarts": 10, "max_iter": 150, "actual_iters_mean": f"{float(r_e3b_10['effective_total_iters_mean']):.1f}",
            "early_stopping": "tol=1e-8 (stricter than 1e-7!)", "restart_selection": "train_ll",
            "accuracy": f"{float(r_e3b_10['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e3b_10['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"Top1 SD={float(r_e3b_10['pop_exit_top1_sd'])*100:.2f}%, CI=[{float(r_e3b_10['pop_exit_top1_ci_lo'])*100:.2f}%,{float(r_e3b_10['pop_exit_top1_ci_hi'])*100:.2f}%]",
            "repro_cmd": "python3 scripts/eval_em_restarts.py --seeds 30 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C9_exp3_budget_1x1500",
            "report_and_lines": f"corridor_extended_results.md:L{find_line_no(EXT_REP/'corridor_extended_results.md','1×1500')}; paper_ready_tables.tex:L{find_line_no(EXT_REP/'paper_ready_tables.tex','1\\times 1500')}",
            "source_file": "results/exp3_budget_summary.csv",
            "experiment_id": "eval_em_restarts.py (Exp 3, Budget 1x1500, early stopped at 433 iters!)",
            "clone_count": 4, "N_train": 600, "N_test": 1000,
            "data_seed_set": "40000..40029", "n_data_seeds": 30,
            "init_seed_formula": "1900000+s*10000+1*500+nt+r*1009",
            "restarts": 1, "max_iter": 1500, "actual_iters_mean": f"{float(r_e3b_1['effective_total_iters_mean']):.1f}",
            "early_stopping": "tol=1e-8 (stopped at 433/1500 iters)", "restart_selection": "train_ll",
            "accuracy": f"{float(r_e3b_1['pop_exit_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_e3b_1['pop_exit_brier_mean']):.5f}",
            "sd_and_ci": f"Top1 SD={float(r_e3b_1['pop_exit_top1_sd'])*100:.2f}%, CI=[{float(r_e3b_1['pop_exit_top1_ci_lo'])*100:.2f}%,{float(r_e3b_1['pop_exit_top1_ci_hi'])*100:.2f}%]",
            "repro_cmd": "python3 scripts/eval_em_restarts.py --seeds 30 --iters 150",
        },
        {
            **base_fields,
            "claim_id": "C10_theory_N600_c8",
            "report_and_lines": f"theoretical_analysis.md:L{find_line_no(EXT_REP/'theoretical_analysis.md','0.1879')}",
            "source_file": "results/theory_brier_curves.csv",
            "experiment_id": "verify_corridor_theory.py (Prop 3, c=8)",
            "clone_count": 8, "N_train": 600, "N_test": "exact_pop",
            "data_seed_set": "72000..72019", "n_data_seeds": 20,
            "init_seed_formula": "720000+s*5000+c*100+nt+r*1009",
            "restarts": 15, "max_iter": 200, "actual_iters_mean": "not_logged_in_theory",
            "early_stopping": "tol=1e-7", "restart_selection": "train_ll",
            "accuracy": f"{float(r_th8['em_N600_top1_mean'])*100:.4f}%",
            "brier": f"{float(r_th8['em_N600_brier_mean']):.5f}",
            "sd_and_ci": f"BS SD={float(r_th8['em_N600_brier_sd']):.4f}, CI=[{float(r_th8['em_N600_brier_ci_lo']):.4f},{float(r_th8['em_N600_brier_ci_hi']):.4f}]",
            "repro_cmd": "python3 scripts/verify_corridor_theory.py --seeds 20",
        },
    ]
    return claims


def _run_reconciled_seed(args):
    """Unified strictly paired benchmark: same 30 data seeds, same init seed schedule,
    c in {4,5,6,8}, N_train in {60, 600, 5000}, R=10 (plus R=1 and R=20 prefixes), max_iter=150,
    AND 3-way Equal-Budget Control at c=4, N_train=600 (tol=1e-8 vs tol=0.0 vs wall-clock cap).
    """
    data_seed, n_test = args
    Q_true = cc.protocol_b_true_Q(4, 0.9)
    L = 4
    shared = [f"SharedTool_{i+1}" for i in range(L)]
    domains = cc.branch_names(4)
    rows = []

    for nt in (60, 600, 5000):
        # Strictly paired data seed shared across ALL c and budgets for this (data_seed, nt)
        ev = cc.sample_paired_branch_events(nt, n_test, n_branches=4, correct_prob=0.9, seed=100000 + nt * 100 + data_seed)
        ds = cc.materialize_protocol_b(ev, L, 4)
        train, test = ds["train"], ds["test"]
        vocab = ds["train_vocab"]
        ep_fn = lambda seq, ep=L: ep

        # Direct empirical frequency estimator Q_emp on the exact same training set (no smoothing)
        counts = np.zeros((4, 4), dtype=np.float64)
        for b, y in ev["train"]:
            counts[b, y] += 1.0
        Q_emp = np.zeros((4, 4), dtype=np.float64)
        for b in range(4):
            if counts[b].sum() > 0:
                Q_emp[b] = counts[b] / counts[b].sum()
            else:
                Q_emp[b] = 0.25
        # Map Q_emp onto full vocab for exact population eval
        emp_full = np.zeros((4, len(vocab)), dtype=np.float64)
        for b in range(4):
            for j, d in enumerate(domains):
                if f"Analyst_{d}" in vocab:
                    emp_full[b, vocab.index(f"Analyst_{d}")] = Q_emp[b, j]
        emp_pop = cc.eval_exact_population_exit(emp_full, vocab, domains, Q_true)
        rows.append({
            "suite": "unified_grid", "data_seed": data_seed, "n_train": nt, "L": L,
            "c": 0, "model": "Empirical-Freq(Q_emp)", "budget_type": "exact",
            "R": 1, "max_iter": 0, "tol": 0.0, "actual_iters": 0, "wall_s": 0.0,
            "train_ll": 0.0,
            "pop_exit_top1": emp_pop["pop_exit_top1"], "pop_exit_brier": emp_pop["pop_exit_brier"],
            "test_exit_top1": emp_pop["pop_exit_top1"], "test_exit_brier": emp_pop["pop_exit_brier"],
        })

        for c in (4, 5, 6, 8):
            base_init = 2000000 + data_seed * 50000 + nt * 100 + c * 17
            max_r = 20 if c == 4 else 10
            models = []
            times = []
            for r in range(max_r):
                t0 = time.perf_counter()
                m = cc.fit_cloned_hmm_single(
                    train, vocab, clones=c, iterations=150, smoothing=0.05,
                    init_mode="dirichlet_1.0", init_seed=base_init + r * 1009, tol=1e-7,
                )
                times.append(time.perf_counter() - t0)
                models.append(m)

            for R_eval in ([1, 10, 20] if c == 4 else [1, 10]):
                sub = models[:R_eval]
                best_m = max(sub, key=lambda x: x.train_ll)
                pop = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
                ev_te = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
                rows.append({
                    "suite": "unified_grid", "data_seed": data_seed, "n_train": nt, "L": L,
                    "c": c, "model": f"Cloned-HMM(c={c},R={R_eval})", "budget_type": f"R={R_eval}x150(tol=1e-7)",
                    "R": R_eval, "max_iter": 150, "tol": 1e-7,
                    "actual_iters": sum(m.iters_run for m in sub),
                    "wall_s": sum(times[:R_eval]),
                    "train_ll": best_m.train_ll,
                    "pop_exit_top1": pop["pop_exit_top1"], "pop_exit_brier": pop["pop_exit_brier"],
                    "test_exit_top1": ev_te["exit_top1"], "test_exit_brier": ev_te["exit_brier"],
                })

        # 3-Way Equal-Budget Control at N_train=600, c=4
        if nt == 600:
            base_b = 3000000 + data_seed * 50000
            budget_specs = [
                # (label, budget_type, R, max_iter, tol)
                ("1x1500_earlystop", "equal_max_iter(tol=1e-8)", 1, 1500, 1e-8),
                ("10x150_earlystop", "equal_max_iter(tol=1e-8)", 10, 150, 1e-8),
                ("1x1500_no_es", "equal_actual_iter(tol=0)", 1, 1500, 0.0),
                ("3x500_no_es", "equal_actual_iter(tol=0)", 3, 500, 0.0),
                ("5x300_no_es", "equal_actual_iter(tol=0)", 5, 300, 0.0),
                ("10x150_no_es", "equal_actual_iter(tol=0)", 10, 150, 0.0),
            ]
            for b_idx, (lbl, btype, R, max_it, tol_val) in enumerate(budget_specs):
                t0 = time.perf_counter()
                best_m, all_ms = cc.fit_cloned_hmm_restarts(
                    train, vocab, clones=4, iterations=max_it, restarts=R,
                    smoothing=0.05, init_mode="dirichlet_1.0",
                    base_init_seed=base_b + b_idx * 500, tol=tol_val,
                )
                ws = time.perf_counter() - t0
                pop = cc.eval_exact_population_exit(best_m.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
                ev_te = cc.eval_cloned_hmm_fast(best_m, test, exit_pos_fn=ep_fn)
                rows.append({
                    "suite": "budget_control", "data_seed": data_seed, "n_train": nt, "L": L,
                    "c": 4, "model": lbl, "budget_type": btype,
                    "R": R, "max_iter": max_it, "tol": tol_val,
                    "actual_iters": sum(m.iters_run for m in all_ms),
                    "wall_s": ws, "train_ll": best_m.train_ll,
                    "pop_exit_top1": pop["pop_exit_top1"], "pop_exit_brier": pop["pop_exit_brier"],
                    "test_exit_top1": ev_te["exit_top1"], "test_exit_brier": ev_te["exit_brier"],
                })

            # Equal wall-clock cap (0.50s): single restart (unbounded iters) vs multi-restart (150 iters/restart)
            wall_cap = 0.50
            # (a) Multi-restart until wall_cap exhausted
            t_start = time.perf_counter()
            wc_models = []
            r_idx = 0
            while (time.perf_counter() - t_start) < wall_cap or r_idx == 0:
                m = cc.fit_cloned_hmm_single(
                    train, vocab, clones=4, iterations=150, smoothing=0.05,
                    init_mode="dirichlet_1.0", init_seed=base_b + 9000 + r_idx * 1009, tol=1e-7,
                )
                wc_models.append(m)
                r_idx += 1
            wc_elapsed = time.perf_counter() - t_start
            best_wc = max(wc_models, key=lambda x: x.train_ll)
            pop_wc = cc.eval_exact_population_exit(best_wc.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
            ev_wc = cc.eval_cloned_hmm_fast(best_wc, test, exit_pos_fn=ep_fn)
            rows.append({
                "suite": "budget_control", "data_seed": data_seed, "n_train": nt, "L": L,
                "c": 4, "model": "multi_restart_wall0.5s", "budget_type": "equal_wall_clock(0.5s)",
                "R": len(wc_models), "max_iter": 150, "tol": 1e-7,
                "actual_iters": sum(m.iters_run for m in wc_models),
                "wall_s": wc_elapsed, "train_ll": best_wc.train_ll,
                "pop_exit_top1": pop_wc["pop_exit_top1"], "pop_exit_brier": pop_wc["pop_exit_brier"],
                "test_exit_top1": ev_wc["exit_top1"], "test_exit_brier": ev_wc["exit_brier"],
            })
            # (b) Single run for same wall_cap (~same elapsed time, tol=0 so it keeps iterating!)
            t_start2 = time.perf_counter()
            # Estimate iterations matching wall_cap (~2500 iters for 0.5s at c=4, cap strictly by time in 250-iter chunks)
            ids = {a: i for i, a in enumerate(vocab)}
            enc = cc._aggregate_sequences(train, ids)
            rng_s = np.random.default_rng(base_b + 9000)
            init0, trans0 = cc._init_parameters("dirichlet_1.0", enc, len(vocab), 4, 0.05, rng_s)
            m_s = cc.ClonedHMMModel(vocab, 4, init0, trans0)
            tot_it_s = 0
            c_val = 4
            size = len(vocab) * c_val
            pseudo = 0.05 / size
            while (time.perf_counter() - t_start2) < wall_cap:
                for _ in range(50):
                    tot_it_s += 1
                    init_acc = np.full(size, pseudo)
                    trans_acc = np.full((size, size), pseudo)
                    for seq, w in enc:
                        T = len(seq)
                        alpha = np.empty((T, c_val))
                        a0 = seq[0]
                        v0 = m_s.initial[a0*c_val:(a0+1)*c_val]
                        alpha[0] = v0 / v0.sum()
                        for t in range(1, T):
                            ap, ac = seq[t-1], seq[t]
                            vt = alpha[t-1] @ m_s.transition[ap*c_val:(ap+1)*c_val, ac*c_val:(ac+1)*c_val]
                            alpha[t] = vt / vt.sum()
                        beta = np.ones(c_val)
                        for t in range(T-1, 0, -1):
                            ap, ac = seq[t-1], seq[t]
                            sp, sc = slice(ap*c_val,(ap+1)*c_val), slice(ac*c_val,(ac+1)*c_val)
                            blk = m_s.transition[sp, sc]
                            xi = alpha[t-1,:,None] * blk * beta[None,:]
                            trans_acc[sp, sc] += (w / xi.sum()) * xi
                            bt = blk @ beta
                            beta = bt / bt.sum()
                        g0 = alpha[0] * beta
                        init_acc[a0*c_val:(a0+1)*c_val] += (w / g0.sum()) * g0
                    m_s.initial = init_acc / init_acc.sum()
                    m_s.transition = trans_acc / trans_acc.sum(axis=-1, keepdims=True)
            wc_elapsed2 = time.perf_counter() - t_start2
            m_s.train_ll = m_s.sequence_log_likelihood(enc)
            pop_s = cc.eval_exact_population_exit(m_s.exit_full_next_matrix(domains, shared), vocab, domains, Q_true)
            ev_s = cc.eval_cloned_hmm_fast(m_s, test, exit_pos_fn=ep_fn)
            rows.append({
                "suite": "budget_control", "data_seed": data_seed, "n_train": nt, "L": L,
                "c": 4, "model": "single_run_wall0.5s", "budget_type": "equal_wall_clock(0.5s)",
                "R": 1, "max_iter": tot_it_s, "tol": 0.0,
                "actual_iters": tot_it_s, "wall_s": wc_elapsed2, "train_ll": m_s.train_ll,
                "pop_exit_top1": pop_s["pop_exit_top1"], "pop_exit_brier": pop_s["pop_exit_brier"],
                "test_exit_top1": ev_s["exit_top1"], "test_exit_brier": ev_s["exit_brier"],
            })

    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, default=30)
    p.add_argument("--n-test", type=int, default=1000)
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    V2_RES.mkdir(parents=True, exist_ok=True)
    claim_csv = V2_RES / "claim_map.csv"
    rec_csv = V2_RES / "reconciled_results.csv"
    raw_csv = V2_RES / "raw_per_seed_results.csv"

    claims = build_claim_map()
    with claim_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(claims[0].keys()))
        w.writeheader()
        w.writerows(claims)
    print(f"[Saved] {claim_csv} ({len(claims)} claims traced)")

    if args.resume and rec_csv.exists() and raw_csv.exists():
        print("[SKIP] reconciled_results.csv already exists (--resume).")
        return

    t0 = time.perf_counter()
    tasks = [(s, args.n_test) for s in range(args.seeds)]
    all_rows = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for res in pool.map(_run_reconciled_seed, tasks):
            all_rows.extend(res)

    with raw_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    grp = {}
    for r in all_rows:
        grp.setdefault((r["suite"], r["n_train"], r["c"], r["model"], r["budget_type"]), []).append(r)

    sum_rows = []
    for (suite, nt, c, model, btype), items in sorted(grp.items()):
        rec = {
            "suite": suite, "n_train": nt, "L": 4, "c": c, "model": model, "budget_type": btype,
            "n_seeds": len(items),
            "R_mean": float(np.mean([x["R"] for x in items])),
            "actual_iters_mean": float(np.mean([x["actual_iters"] for x in items])),
            "wall_s_mean": float(np.mean([x["wall_s"] for x in items])),
        }
        for m in ("pop_exit_top1", "pop_exit_brier", "test_exit_top1", "test_exit_brier", "train_ll"):
            st = cc.paired_bootstrap_ci([x[m] for x in items], n_boot=3000, seed=2025)
            rec[f"{m}_mean"] = st["mean"]
            rec[f"{m}_sd"] = st["sd"]
            rec[f"{m}_ci_lo"] = st["ci_lo"]
            rec[f"{m}_ci_hi"] = st["ci_hi"]
        rec["success_85_rate"] = float(np.mean([x["pop_exit_top1"] >= 0.85 for x in items]))
        sum_rows.append(rec)

    with rec_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(sum_rows[0].keys()))
        w.writeheader()
        w.writerows(sum_rows)

    print(f"[Reconciled Audit DONE in {time.perf_counter() - t0:.1f}s]")
    print("\n=== Unified Strictly-Paired Reconciled Table (B=4, L=4, 30 seeds) ===")
    for r in sum_rows:
        if r["suite"] == "unified_grid":
            print(f"  N={r['n_train']:4d} {r['model']:22s} | PopTop1={r['pop_exit_top1_mean']*100:6.2f}%±{r['pop_exit_top1_sd']*100:4.2f}% | PopBS={r['pop_exit_brier_mean']:.5f}±{r['pop_exit_brier_sd']:.5f} | succ85={r['success_85_rate']*100:4.0f}%")
    print("\n=== 3-Way Equal-Budget Control (B=4, L=4, c=4, N=600, 30 seeds) ===")
    for r in sum_rows:
        if r["suite"] == "budget_control":
            print(f"  {r['budget_type']:25s} | {r['model']:22s} | R={r['R_mean']:4.1f} | actual_it={r['actual_iters_mean']:6.1f} | wall={r['wall_s_mean']:.3f}s | PopTop1={r['pop_exit_top1_mean']*100:5.2f}% | PopBS={r['pop_exit_brier_mean']:.4f} | succ85={r['success_85_rate']*100:4.0f}%")


if __name__ == "__main__":
    main()
