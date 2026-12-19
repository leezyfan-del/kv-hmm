#!/usr/bin/env python3
"""Fixed Offline Predictor & First-Hitting CDF Evaluation on Real FinQA / PEER Splits.

Replaces the biased `First-Return MAE` metric in `eval_predictors_offline.py`
(which compared Markov-1's conditional-on-occurring empirical stage offset against
HMM's thresholded quantile distance `horizon+1`).

Instead evaluates ALL predictors strictly on the SAME proper scoring rules over
held-out test splits (`FinQA 45..99`, zero train/val/test overlap):
  1. Next-Agent Top-1 Acc, Top-2 Acc, Multiclass Brier (↓), NLL (↓)
  2. Strict First-Hitting CDF Brier (↓) at H in {1, 2, 4, 8}:
       - Metric A: All Roles
       - Metric B: Post-Shared-Role Aliased Steps ONLY (where Role Aliasing occurs!)
  3. Exact Shared-Role Conditional History Divergence TV(P(next | role, h1), P(next | role, h2))

Compares 8 fair models:
  - Role-based (unigram)
  - Markov-1 (1-step observable MLE + exact reachable-graph first-hitting DP)
  - Markov-2 (2-step backoff MLE + exact reachable-graph first-hitting DP)
  - Sparse-Markov-4 (4-step backoff MLE + exact reachable-graph first-hitting DP)
  - HMM (1-clone, c=1)
  - Cloned-HMM Model A (locked runtime agent_hmm.json: predecessor_det, R=1, iters=25)
  - Cloned-HMM Model C (c=4 and c=6, Dirichlet(1.0), R=10, max_iter=150, train-LL selection)
  - Oracle (exact future trajectory ground truth)

Outputs:
  experiments/active-hmm/audit-remediation/predictor_comparison_v2.md
  experiments/active-hmm/audit-remediation/predictor_comparison_v2.json
  experiments/active-hmm/audit-remediation/predictor_comparison_v2.csv
"""
from __future__ import annotations

from collections import Counter, defaultdict
import csv
import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKLOAD_DIR = HERE / "workloads"
MODEL_DIR = HERE / "models"
EXT_SCRIPTS = HERE / "corridor_extended" / "scripts"

import importlib.util

def _load_agent_policy_module():
    candidates = [
        ROOT / "runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py",
        Path("/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py"),
        ROOT / "source/KVFlow/python/sglang/srt/hmm_shadow/agent_policy.py",
    ]
    for p in candidates:
        if p.exists():
            spec = importlib.util.spec_from_file_location("standalone_agent_policy", p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
    raise FileNotFoundError(f"Could not find agent_policy.py in {candidates}")

sys.path.insert(0, str(EXT_SCRIPTS))
AgentDistanceHMM = _load_agent_policy_module().AgentDistanceHMM
import corridor_core as cc

H_GRID = (1, 2, 4, 8)
MAX_H = max(H_GRID)


def load_suite_sequences(suite_name: str):
    manifest = json.loads((WORKLOAD_DIR / "manifest.json").read_text())
    info = manifest["suites"][suite_name]
    full_path = WORKLOAD_DIR / info["full_file"]
    data = json.loads(gzip.decompress(full_path.read_bytes()))
    splits = data["splits"]

    def extract(split_key: str):
        seqs = []
        for wf in splits[split_key]:
            if isinstance(wf, list):
                seqs.append([s["agent"] for s in wf])
            elif isinstance(wf, dict) and "steps" in wf:
                seqs.append([s["agent"] for s in wf["steps"]])
            elif isinstance(wf, dict) and "requests" in wf:
                seqs.append([s["agent"] for s in wf["requests"]])
        return seqs

    return extract("train"), extract("val"), extract("test")


def exact_markov_first_hitting_cdf(mk: cc.SparseMarkovModel, history: list[str], vocab: list[str], max_H: int) -> np.ndarray:
    """Exact reachable-state first-hitting CDF on the observed unsmoothed transition graph."""
    k = mk.order
    init_ctx = tuple(([cc.BOS] * (k - 1) + list(history))[-k:]) if mk.use_bos else tuple(history[-k:])
    next_cache = {}

    def get_next(ctx):
        if ctx not in next_cache:
            cnt = None
            for m in range(min(k, len(ctx)), 0, -1):
                c_sub = ctx[-m:]
                if c_sub in mk.tables[m]:
                    cnt = mk.tables[m][c_sub]
                    break
            if cnt is None or sum(cnt.values()) == 0:
                next_cache[ctx] = []
            else:
                s = float(sum(cnt.values()))
                next_cache[ctx] = [(r, v / s) for r, v in cnt.items()]
        return next_cache[ctx]

    cdf = np.zeros((max_H, len(vocab)), dtype=np.float64)
    for j, target in enumerate(vocab):
        dist = {init_ctx: 1.0}
        cum = 0.0
        for h in range(max_H):
            nxt_dist = {}
            step_hit = 0.0
            for ctx, prob in dist.items():
                for nxt_r, pt in get_next(ctx):
                    pn = prob * pt
                    if nxt_r == target:
                        step_hit += pn
                    else:
                        nctx = (ctx + (nxt_r,))[-k:]
                        nxt_dist[nctx] = nxt_dist.get(nctx, 0.0) + pn
            cum = min(1.0, cum + step_hit)
            cdf[h, j] = cum
            dist = nxt_dist
    return cdf


def true_first_hit_indicators(seq: list[str], t: int, vocab: list[str], max_H: int) -> np.ndarray:
    """Return Y[h-1, a] = 1[Delta_a <= h] for strict future h >= 1."""
    v_idx = {a: i for i, a in enumerate(vocab)}
    Y = np.zeros((max_H, len(vocab)), dtype=np.float64)
    for step_off in range(1, min(max_H, len(seq) - 1 - t) + 1):
        ag = seq[t + step_off]
        if ag in v_idx:
            Y[step_off - 1 :, v_idx[ag]] = 1.0
    return Y


def conditional_history_divergence(seqs: list[list[str]]):
    by_role = defaultdict(lambda: defaultdict(Counter))
    for s in seqs:
        for t in range(1, len(s) - 1):
            by_role[s[t]][s[t - 1]][s[t + 1]] += 1
    rows = []
    aliased_roles = set()
    for role, hist_map in sorted(by_role.items()):
        valid = {h: c for h, c in hist_map.items() if sum(c.values()) >= 2}
        keys = sorted(valid.keys())
        if len(keys) < 2:
            continue
        tvs = []
        top_next = {}
        for h in keys:
            tot = sum(valid[h].values())
            best_nxt, best_cnt = valid[h].most_common(1)[0]
            top_next[h] = (best_nxt, best_cnt / tot, tot)
        for i in range(len(keys)):
            for j in range(i + 1, len(keys)):
                c1, c2 = valid[keys[i]], valid[keys[j]]
                t1, t2 = sum(c1.values()), sum(c2.values())
                vocab = set(c1) | set(c2)
                tv = 0.5 * sum(abs(c1[k] / t1 - c2[k] / t2) for k in vocab)
                tvs.append(tv)
        mean_tv = float(np.mean(tvs)) if tvs else 0.0
        if mean_tv > 0.15:
            aliased_roles.add(role)
            rows.append({
                "role": role,
                "num_histories": len(keys),
                "mean_pairwise_tv": mean_tv,
                "examples": {h: {"top_next": v[0], "prob": round(v[1], 3), "n": v[2]} for h, v in list(top_next.items())[:4]},
            })
    return rows, aliased_roles


def evaluate_model_strict(
    name: str,
    test_seqs: list[list[str]],
    vocab: list[str],
    aliased_roles: set[str],
    predict_episode_fn,
) -> dict:
    """Evaluate a predictor cleanly per episode (resetting state at every workflow boundary).
    `predict_episode_fn(seq)` returns a list of `(next_prob_vec [|A|], fh_cdf [MAX_H, |A|])`
    for `t = 0 .. len(seq) - 2`.
    """
    v_idx = {a: i for i, a in enumerate(vocab)}
    n_A = len(vocab)

    top1_hits = 0
    top2_hits = 0
    next_brier_sum = 0.0
    next_nll_sum = 0.0
    n_steps = 0

    aliased_top1 = 0
    aliased_brier = 0.0
    n_aliased = 0

    fh_all_brier = {H: 0.0 for H in H_GRID}
    fh_aliased_brier = {H: 0.0 for H in H_GRID}

    for seq in test_seqs:
        preds = predict_episode_fn(seq)
        for t in range(len(seq) - 1):
            cur = seq[t]
            nxt = seq[t + 1]
            pvec, cdf = preds[t]
            pvec = np.asarray(pvec, dtype=np.float64)
            s = float(pvec.sum())
            if s > 0:
                pvec = pvec / s
            else:
                pvec = np.full(n_A, 1.0 / n_A)

            order = np.argsort(-pvec)
            hit1 = int(vocab[order[0]] == nxt)
            hit2 = int(nxt in (vocab[order[0]], vocab[order[min(1, n_A - 1)]]))
            top1_hits += hit1
            top2_hits += hit2

            y = np.zeros(n_A, dtype=np.float64)
            ni = v_idx[nxt]
            y[ni] = 1.0
            bs_step = float(np.sum((pvec - y) ** 2))
            next_brier_sum += bs_step
            next_nll_sum += -math.log(max(1e-12, float(pvec[ni])))
            n_steps += 1

            Y_fh = true_first_hit_indicators(seq, t, vocab, MAX_H)
            for H in H_GRID:
                # Mean squared CDF error across all |A| roles at horizon H
                err_H = float(np.mean((cdf[H - 1] - Y_fh[H - 1]) ** 2))
                fh_all_brier[H] += err_H
                if cur in aliased_roles:
                    fh_aliased_brier[H] += err_H

            if cur in aliased_roles:
                aliased_top1 += hit1
                aliased_brier += bs_step
                n_aliased += 1

    rec = {
        "method": name,
        "n_steps": n_steps,
        "n_aliased_steps": n_aliased,
        "top1_acc": top1_hits / max(1, n_steps),
        "top2_acc": top2_hits / max(1, n_steps),
        "next_brier": next_brier_sum / max(1, n_steps),
        "next_nll": next_nll_sum / max(1, n_steps),
        "aliased_top1_acc": (aliased_top1 / n_aliased) if n_aliased else float("nan"),
        "aliased_next_brier": (aliased_brier / n_aliased) if n_aliased else float("nan"),
    }
    for H in H_GRID:
        rec[f"fh_all_cdf_brier_H{H}"] = fh_all_brier[H] / max(1, n_steps)
        rec[f"fh_aliased_cdf_brier_H{H}"] = (fh_aliased_brier[H] / n_aliased) if n_aliased else float("nan")
    return rec


def make_hmm_predictor(model, vocab: list[str], is_corridor_core: bool = False):
    """Wrap either runtime AgentDistanceHMM or corridor_core.ClonedHMMModel cleanly."""
    v_idx = {a: i for i, a in enumerate(vocab)}
    m_idx = {a: i for i, a in enumerate(model.agents)}
    n_A = len(vocab)
    fh = model.first_hit_tables(MAX_H)
    c = model.clones
    # Map model agent order -> vocab order
    col_map = [m_idx.get(a, -1) for a in vocab]

    def pred_ep(seq: list[str]):
        out = []
        post = None
        prev_ci = None
        for t in range(len(seq) - 1):
            role = seq[t]
            mi = m_idx.get(role)
            if mi is None:
                out.append((np.full(n_A, 1.0 / n_A), np.zeros((MAX_H, n_A))))
                post = None
                prev_ci = None
                continue
            if is_corridor_core:
                post = model.update_block(prev_ci, post, mi)
                prev_ci = mi
                post_cl = post
            else:
                post = model.update(post, role)
                post_cl = post[mi * c : (mi + 1) * c]
            sl = slice(mi * c, (mi + 1) * c)
            cdf_m = np.einsum("c,hca->ha", post_cl, fh[:, sl, :])
            # Map to vocab order
            cdf_v = np.zeros((MAX_H, n_A), dtype=np.float64)
            for vi, mj in enumerate(col_map):
                if mj >= 0:
                    cdf_v[:, vi] = cdf_m[:, mj]
            out.append((cdf_v[0].copy(), cdf_v))
        return out

    return pred_ep


def run_suite(suite_name: str):
    train_seqs, val_seqs, test_seqs = load_suite_sequences(suite_name)
    # Match locked model training split (train_seqs only — zero test leakage!)
    vocab = sorted({a for s in (train_seqs + val_seqs + test_seqs) for a in s})
    n_A = len(vocab)
    div_rows, aliased_roles = conditional_history_divergence(test_seqs)
    if not aliased_roles:
        # Also detect aliased roles on train+val if test subset is small
        _, aliased_roles = conditional_history_divergence(train_seqs + val_seqs)

    # 1. Role-based (unigram)
    uni = Counter(a for s in train_seqs for a in s)
    tot = float(sum(uni.values()))
    uni_vec = np.array([uni[a] / tot for a in vocab], dtype=np.float64)
    # Geometric first-hitting under i.i.d. unigram: P(Delta_a <= h) = 1 - (1 - p_a)^h
    uni_cdf = np.vstack([1.0 - (1.0 - uni_vec) ** h for h in range(1, MAX_H + 1)])

    def pred_unigram(seq):
        return [(uni_vec, uni_cdf) for _ in range(len(seq) - 1)]

    # 2, 3, 4. Markov-1, Markov-2, Sparse-Markov-4 (exact reachable-graph first-hitting DP)
    smooth = 0.05 / n_A
    mk1 = cc.SparseMarkovModel(1, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train_seqs)
    mk2 = cc.SparseMarkovModel(2, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train_seqs)
    mk4 = cc.SparseMarkovModel(4, vocab, smoothing=smooth, use_bos=True, backoff=True).fit(train_seqs)

    def make_mk_pred(mk_obj):
        cache = {}
        def pred_ep(seq):
            out = []
            for t in range(len(seq) - 1):
                hist = seq[: t + 1]
                key = tuple(hist[-mk_obj.order:])
                if key not in cache:
                    pvec = mk_obj.predict_next_vec(hist)
                    cdf = exact_markov_first_hitting_cdf(mk_obj, hist, vocab, MAX_H)
                    # Use smoothed next-step prob at h=1 for proper NLL, exact reachable CDF for multi-step
                    cache[key] = (pvec, cdf)
                out.append(cache[key])
            return out
        return pred_ep

    # 5. HMM (1-clone, c=1)
    hmm1 = AgentDistanceHMM.fit(train_seqs, clones=1, iterations=25, smoothing=0.1)

    # 6. Cloned-HMM Model A (locked runtime agent_hmm.json)
    model_path = MODEL_DIR / suite_name / "agent_hmm.json"
    if model_path.exists():
        hmm_A = AgentDistanceHMM.load(model_path)
    else:
        hmm_A = AgentDistanceHMM.fit(train_seqs, clones=4, iterations=25, smoothing=0.1)

    # 7. Cloned-HMM Model C (Dirichlet(1.0), R=10, max_iter=150, train-LL selection)
    train_vocab = sorted({a for s in train_seqs for a in s})
    hmm_C4, _ = cc.fit_cloned_hmm_restarts(
        train_seqs, train_vocab, clones=4, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=202604,
    )
    hmm_C6, _ = cc.fit_cloned_hmm_restarts(
        train_seqs, train_vocab, clones=6, iterations=150, restarts=10,
        smoothing=0.05, init_mode="dirichlet_1.0", base_init_seed=202606,
    )

    # 8. Oracle
    v_idx = {a: i for i, a in enumerate(vocab)}
    def pred_oracle(seq):
        out = []
        for t in range(len(seq) - 1):
            pvec = np.zeros(n_A, dtype=np.float64)
            pvec[v_idx[seq[t + 1]]] = 1.0
            cdf = true_first_hit_indicators(seq, t, vocab, MAX_H)
            out.append((pvec, cdf))
        return out

    models = [
        ("Role-based (Unigram)", pred_unigram),
        ("Markov-1", make_mk_pred(mk1)),
        ("Markov-2", make_mk_pred(mk2)),
        ("Sparse-Markov-4", make_mk_pred(mk4)),
        ("HMM (1-clone)", make_hmm_predictor(hmm1, vocab, is_corridor_core=False)),
        (f"Cloned-HMM Model A (locked c={hmm_A.clones})", make_hmm_predictor(hmm_A, vocab, is_corridor_core=False)),
        ("Cloned-HMM Model C (Dirichlet R=10, c=4)", make_hmm_predictor(hmm_C4, vocab, is_corridor_core=True)),
        ("Cloned-HMM Model C (Dirichlet R=10, c=6)", make_hmm_predictor(hmm_C6, vocab, is_corridor_core=True)),
        ("Oracle", pred_oracle),
    ]

    results = [evaluate_model_strict(mname, test_seqs, vocab, aliased_roles, fn) for mname, fn in models]
    return {
        "suite": suite_name,
        "train_workflows": len(train_seqs),
        "val_workflows": len(val_seqs),
        "test_workflows": len(test_seqs),
        "num_agents": n_A,
        "locked_clones": hmm_A.clones,
        "aliased_roles": sorted(aliased_roles),
        "conditional_divergence": div_rows,
        "results": results,
    }


def main():
    t0 = time.perf_counter()
    suites = ["nat-qwen3-b4-4096-64", "nat-qwen3-b4-8192-32", "nat-peer-qwen3-c32"]
    all_out = {}
    csv_rows = []
    lines = [
        "# Fixed Offline Predictor & Strict First-Hitting CDF Evaluation (v2)",
        "",
        "Supersedes `predictor_comparison.md` (which compared Markov-1's conditional-on-occurring stage offset MAE against HMM's quantile-thresholded distance `horizon+1`). All models below are evaluated on **strict proper scoring rules** (Next-Agent Brier, NLL, and First-Hitting CDF Brier over `H in {1,2,4,8}`) with exact per-episode state reset on held-out Test splits (`FinQA 45..99`, zero train/test overlap).",
        "",
    ]

    for s in suites:
        res = run_suite(s)
        all_out[s] = res
        has_alias = bool(res["aliased_roles"])
        lines.append(f"## Suite: `{s}` (Train={res['train_workflows']} wfs, Test={res['test_workflows']} wfs, Agents={res['num_agents']}, Aliased Roles={len(res['aliased_roles'])})")
        lines.append("")
        if has_alias:
            lines.append("| Method | Top-1 Acc | Top-2 Acc | Next Brier (↓) | Aliased Top-1 | FH CDF Brier All H=4 (↓) | FH CDF Brier Aliased H=4 (↓) | FH CDF Brier Aliased H=8 (↓) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        else:
            lines.append("| Method | Top-1 Acc | Top-2 Acc | Next Brier (↓) | Next NLL (↓) | FH CDF Brier All H=2 (↓) | FH CDF Brier All H=4 (↓) |")
            lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | ---: |")

        for r in res["results"]:
            row_c = {"suite": s, **r}
            csv_rows.append(row_c)
            if has_alias:
                lines.append(
                    f"| {r['method']} | {r['top1_acc']*100:.2f}% | {r['top2_acc']*100:.2f}% | "
                    f"{r['next_brier']:.4f} | {r['aliased_top1_acc']*100:.2f}% | "
                    f"{r['fh_all_cdf_brier_H4']:.5f} | {r['fh_aliased_cdf_brier_H4']:.5f} | {r['fh_aliased_cdf_brier_H8']:.5f} |"
                )
            else:
                lines.append(
                    f"| {r['method']} | {r['top1_acc']*100:.2f}% | {r['top2_acc']*100:.2f}% | "
                    f"{r['next_brier']:.4f} | {r['next_nll']:.4f} | "
                    f"{r['fh_all_cdf_brier_H2']:.5f} | {r['fh_all_cdf_brier_H4']:.5f} |"
                )
        lines.append("")
        if res["conditional_divergence"]:
            lines.append("**Shared-Role Conditional Divergence (`TV`):**")
            lines.append("")
            for d in res["conditional_divergence"][:5]:
                ex_str = ", ".join(
                    f"`{h}` -> `{v['top_next']}` ({v['prob']*100:.0f}%, n={v['n']})"
                    for h, v in d["examples"].items()
                )
                lines.append(f"- **`{d['role']}`** ({d['num_histories']} histories, mean pairwise TV = **{d['mean_pairwise_tv']:.3f}**): {ex_str}")
            lines.append("")

    md_p = HERE / "predictor_comparison_v2.md"
    json_p = HERE / "predictor_comparison_v2.json"
    csv_p = HERE / "predictor_comparison_v2.csv"
    md_p.write_text("\n".join(lines) + "\n")
    json_p.write_text(json.dumps(all_out, indent=2, ensure_ascii=False) + "\n")
    with csv_p.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(csv_rows[0].keys()))
        w.writeheader()
        w.writerows(csv_rows)

    print(md_p.read_text())
    print(f"[eval_predictors_offline_v2 DONE in {time.perf_counter()-t0:.1f}s]")


if __name__ == "__main__":
    main()
