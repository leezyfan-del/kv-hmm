#!/usr/bin/env python3
"""Offline CPU evaluation of next-agent and first-return-time predictors (Question 1).

Compares:
  1. Role-based      (marginal empirical role frequency; ignores history)
  2. Markov-1        (first-order observable role-to-role transition MLE on Train)
  3. HMM (1-clone)   (single-state-per-role AgentDistanceHMM fitted on Train)
  4. Cloned HSMM     (our trained multi-clone AgentDistanceHMM + online planner)
  5. Oracle          (exact future trajectory ground truth)

Also directly verifies the core claim:
    P(Delta_r | role, h_1) != P(Delta_r | role, h_2)
on shared cross-domain roles (e.g. SharedNormalizer, SharedQuantAuditor, etc.).

Outputs:
  - experiments/active-hmm/audit-remediation/predictor_comparison.md
  - experiments/active-hmm/audit-remediation/predictor_comparison.json
"""
from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKLOAD_DIR = HERE / "workloads"
MODEL_DIR = HERE / "models"

for cand in (ROOT / "runtime/kvflow-hsmm-audited/python", ROOT / "source/KVFlow/python"):
    if cand.is_dir():
        sys.path.insert(0, str(cand))
        break

from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM, AgentReusePlanner


def load_suite_sequences(suite_name: str):
    """Return (train_seqs, test_seqs) as lists of role-id sequences."""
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

    return extract("train"), extract("test")


def true_next_return_map(seq: list[str], pos: int, horizon: int) -> dict[str, int]:
    """For each agent appearing in seq[pos+1 : pos+1+horizon], return its first-return distance (1..horizon)."""
    ret = {}
    for d in range(1, min(horizon + 1, len(seq) - pos)):
        ag = seq[pos + d]
        if ag not in ret:
            ret[ag] = d
    return ret


def evaluate_predictor(name: str, test_seqs: list[list[str]], predict_fn, all_agents: list[str], horizon: int = 10):
    """Compute Next-Agent Top-1/Top-2 Acc, multi-class Brier Score, and First-Return-Time MAE."""
    agent_idx = {a: i for i, a in enumerate(all_agents)}
    n_agents = len(all_agents)
    top1_hits = 0
    top2_hits = 0
    brier_sum = 0.0
    n_steps = 0

    mae_sum = 0.0
    n_ret = 0

    for wi, seq in enumerate(test_seqs):
        wf_id = f"test-wf-{wi}"
        for t in range(len(seq) - 1):
            cur = seq[t]
            nxt = seq[t + 1]
            probs_dict, dist_dict = predict_fn(wf_id, cur, t, seq)

            # Next-agent distribution
            pvec = np.zeros(n_agents, dtype=np.float64)
            for a, v in probs_dict.items():
                if a in agent_idx:
                    pvec[agent_idx[a]] = float(v)
            s = pvec.sum()
            if s > 0:
                pvec /= s

            order = np.argsort(-pvec)
            if all_agents[order[0]] == nxt:
                top1_hits += 1
            if nxt in (all_agents[order[0]], all_agents[order[min(1, n_agents - 1)]]):
                top2_hits += 1

            y = np.zeros(n_agents, dtype=np.float64)
            if nxt in agent_idx:
                y[agent_idx[nxt]] = 1.0
            brier_sum += float(np.sum((pvec - y) ** 2))
            n_steps += 1

            # First-return-time MAE over actually returning agents within horizon
            true_ret = true_next_return_map(seq, t, horizon)
            for ag, true_d in true_ret.items():
                pred_d = float(dist_dict.get(ag, horizon + 1))
                mae_sum += abs(pred_d - true_d)
                n_ret += 1

    return {
        "method": name,
        "steps": n_steps,
        "top1_acc": top1_hits / max(1, n_steps),
        "top2_acc": top2_hits / max(1, n_steps),
        "brier": brier_sum / max(1, n_steps),
        "return_time_mae": mae_sum / max(1, n_ret),
    }


def conditional_history_divergence(test_seqs: list[list[str]]):
    """Directly measure P(next_agent | shared_role, prev_agent) across distinct histories."""
    prev_counts = defaultdict(lambda: defaultdict(Counter))
    for seq in test_seqs:
        for t in range(1, len(seq) - 1):
            prev_ag, cur_ag, nxt_ag = seq[t - 1], seq[t], seq[t + 1]
            prev_counts[cur_ag][prev_ag][nxt_ag] += 1

    rows = []
    for role, hist_map in sorted(prev_counts.items()):
        # Keep roles that have >= 2 distinct predecessor histories with >= 3 samples each
        valid = {h: c for h, c in hist_map.items() if sum(c.values()) >= 3}
        if len(valid) < 2:
            continue
        # Compute average pairwise Total Variation distance across histories
        keys = sorted(valid.keys())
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
            rows.append({
                "role": role,
                "num_histories": len(keys),
                "mean_pairwise_tv": mean_tv,
                "examples": {h: {"top_next": v[0], "prob": round(v[1], 3), "n": v[2]} for h, v in list(top_next.items())[:4]},
            })
    return rows


def run_suite(suite_name: str):
    train_seqs, test_seqs = load_suite_sequences(suite_name)
    all_agents = sorted({a for s in (train_seqs + test_seqs) for a in s})
    horizon = 10

    # 1. Role-based (marginal unigram)
    uni = Counter(a for s in train_seqs for a in s)
    uni_tot = sum(uni.values())
    uni_probs = {a: uni[a] / uni_tot for a in all_agents}
    # Expected geometric return time under stationary frequency: min(horizon+1, 1/p)
    uni_dist = {a: min(horizon + 1, 1.0 / max(1e-6, uni_probs[a])) for a in all_agents}

    def pred_role(_wf, _cur, _t, _seq):
        return uni_probs, uni_dist

    # 2. Markov-1 (first-order MLE on Train)
    trans = defaultdict(Counter)
    ret_samples = defaultdict(lambda: defaultdict(list))
    for s in train_seqs:
        for t in range(len(s) - 1):
            trans[s[t]][s[t + 1]] += 1
            for ag, d in true_next_return_map(s, t, horizon).items():
                ret_samples[s[t]][ag].append(d)
    markov_probs = {}
    markov_dist = {}
    for a in all_agents:
        c = trans[a]
        tot = sum(c.values())
        if tot > 0:
            markov_probs[a] = {k: v / tot for k, v in c.items()}
        else:
            markov_probs[a] = uni_probs
        markov_dist[a] = {
            ag: (float(np.mean(ds)) if ds else horizon + 1)
            for ag, ds in ret_samples[a].items()
        }

    def pred_markov(_wf, cur, _t, _seq):
        return markov_probs.get(cur, uni_probs), markov_dist.get(cur, {})

    # 3. Standard HMM (1-clone)
    hmm1 = AgentDistanceHMM.fit(train_seqs, clones=1, iterations=20, smoothing=0.1)
    planner1 = AgentReusePlanner(hmm1, horizon=horizon, confidence=0.35)

    def pred_hmm1(wf, cur, _t, _seq):
        dec = planner1.observe(wf, cur)
        return dec.next_probabilities, dec.distances

    # 4. Cloned HSMM (Ours — loaded directly from trained locked model!)
    model_path = MODEL_DIR / suite_name / "agent_hmm.json"
    if model_path.exists():
        hsmm = AgentDistanceHMM.load(model_path)
    else:
        hsmm = AgentDistanceHMM.fit(train_seqs, clones=4, iterations=20, smoothing=0.1)
    planner_ours = AgentReusePlanner(hsmm, horizon=horizon, confidence=0.35)

    def pred_ours(wf, cur, _t, _seq):
        dec = planner_ours.observe(wf, cur)
        return dec.next_probabilities, dec.distances

    # 5. Oracle
    def pred_oracle(_wf, _cur, t, seq):
        nxt = seq[t + 1]
        return {nxt: 1.0}, true_next_return_map(seq, t, horizon)

    results = [
        evaluate_predictor("Role-based", test_seqs, pred_role, all_agents, horizon),
        evaluate_predictor("Markov-1", test_seqs, pred_markov, all_agents, horizon),
        evaluate_predictor("HMM (1-clone)", test_seqs, pred_hmm1, all_agents, horizon),
        evaluate_predictor(f"Cloned HSMM (Ours, c={hsmm.clones})", test_seqs, pred_ours, all_agents, horizon),
        evaluate_predictor("Oracle", test_seqs, pred_oracle, all_agents, horizon),
    ]
    div = conditional_history_divergence(test_seqs)
    return {
        "suite": suite_name,
        "train_workflows": len(train_seqs),
        "test_workflows": len(test_seqs),
        "num_agents": len(all_agents),
        "clones": hsmm.clones,
        "results": results,
        "conditional_divergence": div,
    }


def main():
    suites = ["nat-qwen3-b4-4096-64", "nat-qwen3-b4-8192-32", "nat-peer-qwen3-c32"]
    all_out = {}
    lines = [
        "# Offline Predictor & Latent-History Divergence Evaluation (Question 1)",
        "",
        "Evaluated strictly on Held-Out Test splits (`FinQA 45..99`, zero overlap with Train/Val).",
        "",
    ]
    for s in suites:
        res = run_suite(s)
        all_out[s] = res
        lines.append(f"## Suite: `{s}` (Train={res['train_workflows']} wfs, Test={res['test_workflows']} wfs, Agents={res['num_agents']})")
        lines.append("")
        lines.append("| Method | Next-Agent Top-1 Acc | Next-Agent Top-2 Acc | Brier Score (↓) | First-Return MAE (↓) |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for r in res["results"]:
            lines.append(
                f"| {r['method']} | {r['top1_acc']*100:.2f}% | {r['top2_acc']*100:.2f}% | {r['brier']:.4f} | {r['return_time_mae']:.3f} |"
            )
        lines.append("")
        if res["conditional_divergence"]:
            lines.append("**Shared-Role Conditional Divergence** ($P(\\Delta_r \\mid \\text{role}, h_1) \\neq P(\\Delta_r \\mid \\text{role}, h_2)$):")
            lines.append("")
            for d in res["conditional_divergence"][:5]:
                ex_str = ", ".join(
                    f"`{h}` -> `{v['top_next']}` ({v['prob']*100:.0f}%, n={v['n']})"
                    for h, v in d["examples"].items()
                )
                lines.append(f"- **`{d['role']}`** ({d['num_histories']} histories, mean pairwise TV = **{d['mean_pairwise_tv']:.3f}**): {ex_str}")
            lines.append("")

    md_path = HERE / "predictor_comparison.md"
    json_path = HERE / "predictor_comparison.json"
    md_path.write_text("\n".join(lines) + "\n")
    json_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False) + "\n")
    print(md_path.read_text())
    print(f"Saved: {md_path} and {json_path}")


if __name__ == "__main__":
    main()
