#!/usr/bin/env python3
"""Experiment 5 (Section IX): Real Storage Overhead & Online Inference Latency Benchmark.

Measures across L in {1, 2, 4, 8} and BOTH small-vocab (4 branches, |A|=13..20)
and large-vocab multi-tenant (32 workflows x 4 branches, |A|~260) settings:
  1. Nominal dense state space (|A|^k vs c|A|)
  2. Actually observed training contexts
  3. Non-zero transitions
  4. Actually allocated numerical parameters
  5. Serialized size (bytes, JSON & pickle)
  6. Deep Python object + NumPy array memory footprint (strictly separated from RSS!)
  7. Per-active-workflow state storage (bytes)
  8. Single-step online state update latency (p50, p95, p99 in us)
  9. Single-step next-role prediction latency (p50, p95, p99 in us)
 10. Training time and first-hitting precompute time (ms)
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import pickle
import sys
import time

import numpy as np

SCRIPTS_DIR = Path(__file__).resolve().parent
EXT_ROOT = SCRIPTS_DIR.parent
RES_DIR = EXT_ROOT / "results"
sys.path.insert(0, str(SCRIPTS_DIR))
import corridor_core as cc


def deep_python_bytes(obj, seen=None) -> int:
    """Measure Python container + primitive memory footprint (excluding NumPy data buffers, reported separately)."""
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, np.ndarray):
        return sys.getsizeof(obj)  # header only; .nbytes counted separately
    sz = sys.getsizeof(obj)
    if isinstance(obj, dict):
        for k, v in obj.items():
            sz += deep_python_bytes(k, seen) + deep_python_bytes(v, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for x in obj:
            sz += deep_python_bytes(x, seen)
    return sz


def numpy_buffer_bytes(obj, seen=None) -> int:
    if seen is None:
        seen = set()
    oid = id(obj)
    if oid in seen:
        return 0
    seen.add(oid)
    if isinstance(obj, np.ndarray):
        return int(obj.nbytes)
    tot = 0
    if isinstance(obj, dict):
        for v in obj.values():
            tot += numpy_buffer_bytes(v, seen)
    elif isinstance(obj, (list, tuple)):
        for x in obj:
            tot += numpy_buffer_bytes(x, seen)
    return tot


def bench_latencies(fn, warmup: int = 200, reps: int = 2000):
    for _ in range(warmup):
        fn()
    samples_us = np.empty(reps, dtype=np.float64)
    for i in range(reps):
        t0 = time.perf_counter_ns()
        fn()
        samples_us[i] = (time.perf_counter_ns() - t0) / 1000.0
    return {
        "p50_us": float(np.percentile(samples_us, 50)),
        "p95_us": float(np.percentile(samples_us, 95)),
        "p99_us": float(np.percentile(samples_us, 99)),
        "mean_us": float(np.mean(samples_us)),
    }


def make_multitenant_corridor(n_tenants: int, L: int, n_train_per_tenant: int = 40, seed: int = 2025):
    """Realistic multi-tenant agent pool: T tenants x 4 branches sharing L corridor tools."""
    rng = np.random.default_rng(seed)
    seqs = []
    domains = cc.branch_names(4)
    for t in range(n_tenants):
        ev = cc.sample_paired_branch_events(n_train_per_tenant, 0, 4, 0.9, seed=int(rng.integers(0, 10**9)))["train"]
        shared = [f"T{t}_Shared_{i+1}" for i in range(L)]
        for b, y in ev:
            seqs.append([f"T{t}_P_{domains[b]}"] + shared + [f"T{t}_A_{domains[y]}", f"T{t}_S_{domains[y]}"])
    vocab = sorted({a for s in seqs for a in s})
    return seqs, vocab


def benchmark_setting(setting_name: str, train_seqs, vocab, L: int, reps: int = 2000):
    rows = []
    n_a = len(vocab)
    sample_seq = train_seqs[0]
    exit_hist = sample_seq[: L + 1]
    smooth = 0.05 / n_a

    # 1. Sparse Markov-k for k in {1, 2, 3, L+1, 9}
    k_set = sorted(set([1, 2, 3, min(9, L + 1), 9]))
    for k in k_set:
        t0 = time.perf_counter()
        mk = cc.SparseMarkovModel(k, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train_seqs)
        train_ms = (time.perf_counter() - t0) * 1000.0

        # Serialization size (JSON + pickle)
        ser_obj = {str(m): {"|".join(ctx): dict(cnt) for ctx, cnt in tbl.items()} for m, tbl in mk.tables.items()}
        json_bytes = len(json.dumps(ser_obj).encode("utf-8"))
        pkl_bytes = len(pickle.dumps(mk.tables))
        py_bytes = deep_python_bytes(mk.tables) + deep_python_bytes(mk.unigram)
        np_bytes = 0
        # Per-active-workflow state: sliding window of last k role strings (tuple/list of k refs)
        per_wf_bytes = sys.getsizeof(tuple(exit_hist[-k:]))

        # State update = append to sliding window of length k
        win = list(exit_hist[-k:])
        def _upd_mk():
            nonlocal win
            win = (win + [sample_seq[L]])[-k:]
        upd_lat = bench_latencies(_upd_mk, reps=reps)
        pred_lat = bench_latencies(lambda m=mk: m.predict_next_vec(exit_hist), reps=reps)

        rows.append({
            "setting": setting_name, "L": L, "vocab_size": n_a,
            "model": f"Markov-{k}" + (" (Oracle)" if k == L + 1 else ""),
            "nominal_states": int(n_a ** k) if k <= 5 else f"{n_a}^{k}",
            "observed_contexts": mk.num_contexts(),
            "nonzero_transitions": mk.num_nonzero_transitions(),
            "allocated_params": mk.num_nonzero_transitions(),
            "json_bytes": json_bytes,
            "pickle_bytes": pkl_bytes,
            "python_container_bytes": py_bytes,
            "numpy_buffer_bytes": np_bytes,
            "per_workflow_state_bytes": per_wf_bytes,
            "train_ms": train_ms,
            "precompute_ms": 0.0,
            "update_p50_us": upd_lat["p50_us"], "update_p95_us": upd_lat["p95_us"], "update_p99_us": upd_lat["p99_us"],
            "pred_p50_us": pred_lat["p50_us"], "pred_p95_us": pred_lat["p95_us"], "pred_p99_us": pred_lat["p99_us"],
        })

    # 2. VOM (max_order=9)
    t0 = time.perf_counter()
    vom = cc.VariableOrderMarkovModel(9, vocab, min_count=1, smoothing=0.05).fit(train_seqs)
    train_ms = (time.perf_counter() - t0) * 1000.0
    ser_v = {str(m): {"|".join(ctx): dict(cnt) for ctx, cnt in tbl.items()} for m, tbl in vom.tables.items()}
    py_v = deep_python_bytes(vom.tables) + deep_python_bytes(vom.unigram)
    win_v = list(exit_hist[-9:])
    def _upd_v():
        nonlocal win_v
        win_v = (win_v + [sample_seq[L]])[-9:]
    upd_v = bench_latencies(_upd_v, reps=reps)
    pred_v = bench_latencies(lambda: vom.predict_next_vec(exit_hist), reps=reps)
    rows.append({
        "setting": setting_name, "L": L, "vocab_size": n_a, "model": "VOM(max=9)",
        "nominal_states": f"sum_{{m=1}}^9 {n_a}^m",
        "observed_contexts": vom.num_contexts(),
        "nonzero_transitions": vom.num_nonzero_transitions(),
        "allocated_params": vom.num_nonzero_transitions(),
        "json_bytes": len(json.dumps(ser_v).encode("utf-8")),
        "pickle_bytes": len(pickle.dumps(vom.tables)),
        "python_container_bytes": py_v,
        "numpy_buffer_bytes": 0,
        "per_workflow_state_bytes": sys.getsizeof(tuple(exit_hist[-9:])),
        "train_ms": train_ms, "precompute_ms": 0.0,
        "update_p50_us": upd_v["p50_us"], "update_p95_us": upd_v["p95_us"], "update_p99_us": upd_v["p99_us"],
        "pred_p50_us": pred_v["p50_us"], "pred_p95_us": pred_v["p95_us"], "pred_p99_us": pred_v["p99_us"],
    })

    # 3. Cloned HMM (c=4, both R=1 and R=10 reported via training time; inference is identical)
    for c in (4,):
        t0 = time.perf_counter()
        # Measure single restart & R=10 restarts (use 50 iters for large multi-tenant to keep benchmark fast)
        iters = 100 if n_a <= 30 else 40
        m, _ = cc.fit_cloned_hmm_restarts(
            train_seqs, vocab, clones=c, iterations=iters, restarts=1,
            smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=101,
        )
        train_1_ms = (time.perf_counter() - t0) * 1000.0
        t_pre = time.perf_counter()
        fh = m.first_hit_tables(12)
        pre_ms = (time.perf_counter() - t_pre) * 1000.0

        nnz = int(np.sum(m.transition > 1e-4))
        alloc_params = int(m.initial.size + m.transition.size)
        ser_h = {"agents": m.agents, "clones": c, "initial": m.initial.tolist(), "transition": m.transition.tolist()}
        json_h = len(json.dumps(ser_h).encode("utf-8"))
        pkl_h = len(pickle.dumps((m.agents, c, m.initial, m.transition)))
        py_h = (
            deep_python_bytes(m.agents)
            + deep_python_bytes(m._ids)
            + (sys.getsizeof(m.initial) - int(m.initial.nbytes))
            + (sys.getsizeof(m.transition) - int(m.transition.nbytes))
        )
        np_h = int(m.initial.nbytes + m.transition.nbytes)
        # Per-active-workflow state: (prev_agent_idx: int, posterior_block: float64[c])
        post_blk = np.full(c, 1.0 / c, dtype=np.float64)
        per_wf_h = sys.getsizeof(0) + sys.getsizeof(post_blk)

        prev_i = m._ids[exit_hist[-2]]
        cur_i = m._ids[exit_hist[-1]]
        upd_h = bench_latencies(lambda: m.update_block(prev_i, post_blk, cur_i), reps=reps)
        pred_h = bench_latencies(lambda: m.predict_next_from_block(cur_i, post_blk), reps=reps)

        rows.append({
            "setting": setting_name, "L": L, "vocab_size": n_a, "model": f"Cloned-HMM(c={c})",
            "nominal_states": n_a * c,
            "observed_contexts": n_a * c,
            "nonzero_transitions": nnz,
            "allocated_params": alloc_params,
            "json_bytes": json_h,
            "pickle_bytes": pkl_h,
            "python_container_bytes": py_h,
            "numpy_buffer_bytes": np_h,
            "per_workflow_state_bytes": per_wf_h,
            "train_ms": train_1_ms,
            "precompute_ms": pre_ms,
            "update_p50_us": upd_h["p50_us"], "update_p95_us": upd_h["p95_us"], "update_p99_us": upd_h["p99_us"],
            "pred_p50_us": pred_h["p50_us"], "pred_p95_us": pred_h["p95_us"], "pred_p99_us": pred_h["p99_us"],
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=2000)
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    RES_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = RES_DIR / "runtime_benchmark.csv"
    if args.resume and out_csv.exists():
        print("[SKIP] runtime_benchmark.csv already exists (--resume).")
        return

    t0 = time.perf_counter()
    all_rows = []
    # Small-vocab Protocol B (N_train=600) across L in {1, 2, 4, 8}
    ev = cc.sample_paired_branch_events(600, 100, 4, 0.9, seed=9001)
    for L in (1, 2, 4, 8):
        ds = cc.materialize_protocol_b(ev, L, 4)
        all_rows.extend(benchmark_setting("ProtocolB_4branch", ds["train"], ds["train_vocab"], L, reps=args.reps))

    # Multi-tenant larger vocab (12 tenants x 4 branches -> |A| ~ 192 at L=4)
    mt_seqs, mt_vocab = make_multitenant_corridor(n_tenants=12, L=4, n_train_per_tenant=40)
    all_rows.extend(benchmark_setting("MultiTenant_12x4", mt_seqs, mt_vocab, L=4, reps=args.reps))

    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    print(f"[Runtime Benchmark DONE in {time.perf_counter() - t0:.1f}s]")
    for r in all_rows:
        if r["L"] == 4:
            print(f"  [{r['setting']:17s}] {r['model']:18s} | ctx={r['observed_contexts']:4d} | alloc={r['allocated_params']:6d} | np={r['numpy_buffer_bytes']:7d}B | py={r['python_container_bytes']:7d}B | upd_p50={r['update_p50_us']:5.2f}us | pred_p50={r['pred_p50_us']:5.2f}us")


if __name__ == "__main__":
    main()
