#!/usr/bin/env python3
"""Offline stress test: k-th order Markov vs Cloned HMM on variable-length shared corridors.

Demonstrates why fixed-order Markov-k (even Markov-2/Markov-3) fails when an agent
workflow traverses L >= k consecutive shared roles (e.g. SharedTool_1 -> ... -> SharedTool_L),
whereas Cloned HMM propagates latent branch identity across arbitrary corridor lengths
with only O(c * |A|) states and O(c^2) online filtering.
"""
from collections import Counter, defaultdict
import importlib.util
import json
from pathlib import Path
import random
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

# Load AgentDistanceHMM directly without triggering full sglang runtime imports
AP_CANDIDATES = [
    ROOT / "runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py",
    Path("/root/autodl-tmp/KVFlow-NeurIPS2025/runtime/kvflow-hsmm-audited/python/sglang/srt/hmm_shadow/agent_policy.py"),
]
ap_path = next((p for p in AP_CANDIDATES if p.is_file()), None)
if ap_path is None:
    raise FileNotFoundError("Could not locate agent_policy.py")
spec = importlib.util.spec_from_file_location("agent_policy", ap_path)
ap = importlib.util.module_from_spec(spec)
sys.modules["agent_policy"] = ap
spec.loader.exec_module(ap)
AgentDistanceHMM = ap.AgentDistanceHMM


def generate_corridor_dataset(corridor_len: int, n_branches: int = 4, n_train: int = 60, n_test: int = 40, noise: float = 0.05, seed: int = 2025):
    """4 domain branches share a corridor of L consecutive shared tool agents before diverging."""
    rng = random.Random(seed + corridor_len * 37)
    domains = ["Macro", "Valuation", "Credit", "Accounting"][:n_branches]
    shared = [f"SharedTool_{i+1}" for i in range(corridor_len)]

    def sample_seq():
        b = rng.randrange(n_branches)
        d = domains[b]
        # With small probability `noise`, switch to another branch at exit to make it realistic
        exit_b = b if rng.random() >= noise else (b + 1) % n_branches
        exit_d = domains[exit_b]
        return [f"Planner_{d}"] + shared + [f"Analyst_{exit_d}", f"Summary_{exit_d}"]

    train = [sample_seq() for _ in range(n_train)]
    test = [sample_seq() for _ in range(n_test)]
    agents = sorted({a for s in train + test for a in s})
    return train, test, agents, shared[-1]


def eval_markov_k(train, test, agents, k: int, exit_role: str):
    tables = [defaultdict(Counter) for _ in range(k + 1)]
    for seq in train:
        for i in range(len(seq) - 1):
            for order in range(1, k + 1):
                if i >= order - 1:
                    ctx = tuple(seq[i - order + 1 : i + 1])
                    tables[order][ctx][seq[i + 1]] += 1

    tot = ok1 = exit_tot = exit_ok = 0
    brier = exit_brier = 0.0
    for seq in test:
        for i in range(len(seq) - 1):
            nxt = seq[i + 1]
            cnt = None
            for order in range(min(k, i + 1), 0, -1):
                ctx = tuple(seq[i - order + 1 : i + 1])
                if ctx in tables[order]:
                    cnt = tables[order][ctx]
                    break
            s = sum(cnt.values()) if cnt else 0
            probs = {a: (cnt.get(a, 0) / s) for a in agents} if s > 0 else {a: 1.0 / len(agents) for a in agents}
            pred = max(probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
            br = sum((probs[a] - (1.0 if a == nxt else 0.0)) ** 2 for a in agents)
            tot += 1
            ok1 += int(pred == nxt)
            brier += br
            if seq[i] == exit_role:
                exit_tot += 1
                exit_ok += int(pred == nxt)
                exit_brier += br
    return {
        "top1": ok1 / tot,
        "brier": brier / tot,
        "exit_top1": exit_ok / exit_tot,
        "exit_brier": exit_brier / exit_tot,
        "dense_states": len(agents) ** k,
    }


def eval_cloned_hmm(train, test, agents, clones: int, exit_role: str, iterations: int = 80, restarts: int = 8, seed: int = 42):
    """Symmetry-breaking Dirichlet-initialized Baum-Welch EM (Dedieu et al. 2019 / CSCG).

    Random Dirichlet initialization breaks clone symmetry across multi-step shared corridors
    (where inner corridor roles share a single immediate predecessor).
    """
    rng = np.random.default_rng(seed)
    ids = {a: i for i, a in enumerate(agents)}
    encoded = [[ids[a] for a in seq] for seq in train]
    size = len(agents) * clones
    smoothing = 0.05

    best_model = None
    best_ll = -1e18
    for _ in range(restarts):
        init = rng.dirichlet(np.ones(size))
        trans = rng.dirichlet(np.ones(size), size=size)
        model = AgentDistanceHMM(agents, clones, init, trans)
        for _ in range(iterations):
            initial = np.full(size, smoothing / size)
            transitions = np.full((size, size), smoothing / size)
            for seq in encoded:
                blocks = [slice(a * clones, (a + 1) * clones) for a in seq]
                alpha = np.empty((len(seq), clones))
                a0 = model.initial[blocks[0]]
                alpha[0] = a0 / a0.sum()
                for t in range(1, len(seq)):
                    block = model.transition[blocks[t - 1], blocks[t]]
                    at = alpha[t - 1] @ block
                    alpha[t] = at / at.sum()
                beta = np.ones(clones)
                for t in range(len(seq) - 1, 0, -1):
                    block = model.transition[blocks[t - 1], blocks[t]]
                    xi = alpha[t - 1, :, None] * block * beta
                    transitions[blocks[t - 1], blocks[t]] += xi / xi.sum()
                    bt = block @ beta
                    beta = bt / bt.sum()
                g0 = alpha[0] * beta
                initial[blocks[0]] += g0 / g0.sum()
            model.initial = initial / initial.sum()
            model.transition = transitions / transitions.sum(axis=-1, keepdims=True)
        ll = 0.0
        for seq in train:
            post = None
            for a in seq:
                if post is not None:
                    nxt_p = (post @ model.transition).reshape(len(agents), clones).sum(axis=1)
                    ll += float(np.log(max(1e-12, nxt_p[ids[a]])))
                post = model.update(post, a)
        if ll > best_ll:
            best_ll = ll
            best_model = model

    model = best_model
    tot = ok1 = exit_tot = exit_ok = 0
    brier = exit_brier = 0.0
    for seq in test:
        post = None
        for i in range(len(seq) - 1):
            post = model.update(post, seq[i])
            nxt = seq[i + 1]
            vec = (post @ model.transition).reshape(len(model.agents), clones).sum(axis=1)
            probs = {model.agents[j]: float(vec[j]) for j in range(len(model.agents))}
            pred = max(probs.items(), key=lambda kv: (kv[1], kv[0]))[0]
            br = sum((probs[a] - (1.0 if a == nxt else 0.0)) ** 2 for a in agents)
            tot += 1
            ok1 += int(pred == nxt)
            brier += br
            if seq[i] == exit_role:
                exit_tot += 1
                exit_ok += int(pred == nxt)
                exit_brier += br
    return {
        "top1": ok1 / tot,
        "brier": brier / tot,
        "exit_top1": exit_ok / exit_tot,
        "exit_brier": exit_brier / exit_tot,
        "dense_states": len(agents) * clones,
    }


def main():
    results = {}
    lines = [
        "# Multi-Step Shared Corridor Stress Test (`Markov-k` vs `Cloned HMM`)",
        "",
        "4 branching workflows (`Macro`, `Valuation`, `Credit`, `Accounting`) share `L` consecutive tool roles (`SharedTool_1 -> ... -> SharedTool_L`) before diverging back to domain-specific `Analyst` roles (Train=60, Test=40, branch-switch noise=5%).",
        "",
        "## Corridor-Exit Next-Agent Top-1 Accuracy & Brier Score (Held-Out Test)",
        "",
        "| Corridor Length `L` | `|A|` | Markov-1 Exit Acc (Brier) | Markov-2 Exit Acc (Brier) | Markov-3 Exit Acc (Brier) | **Cloned HMM (c=4) Exit Acc (Brier)** | State Space (`M2` / `M3` / `Cloned`) |",
        "| :---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for L in (1, 2, 3, 4):
        train, test, agents, exit_role = generate_corridor_dataset(L)
        m1 = eval_markov_k(train, test, agents, 1, exit_role)
        m2 = eval_markov_k(train, test, agents, 2, exit_role)
        m3 = eval_markov_k(train, test, agents, 3, exit_role)
        ch = eval_cloned_hmm(train, test, agents, clones=4, exit_role=exit_role)
        results[f"L={L}"] = {"num_agents": len(agents), "markov1": m1, "markov2": m2, "markov3": m3, "cloned_hmm_c4": ch}
        lines.append(
            f"| `L={L}` | {len(agents)} | "
            f"{m1['exit_top1']*100:.1f}% ({m1['exit_brier']:.3f}) | "
            f"{m2['exit_top1']*100:.1f}% ({m2['exit_brier']:.3f}) | "
            f"{m3['exit_top1']*100:.1f}% ({m3['exit_brier']:.3f}) | "
            f"**{ch['exit_top1']*100:.1f}% ({ch['exit_brier']:.3f})** | "
            f"{m2['dense_states']:,} / {m3['dense_states']:,} / **{ch['dense_states']}** |"
        )
    lines.append("")
    md = "\n".join(lines) + "\n"
    (HERE / "corridor_stress_test.md").write_text(md)
    (HERE / "corridor_stress_test.json").write_text(json.dumps(results, indent=2) + "\n")
    print(md)


if __name__ == "__main__":
    main()
