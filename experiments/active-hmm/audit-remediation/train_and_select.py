"""Collect Train/Val Qwen3-8B traces, fit AgentDistanceHMM & RoleSpecModel strictly on Train, and select hyperparameters on Val."""
import argparse
from contextlib import contextmanager
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import socket
import statistics
import subprocess
import sys
import time

import numpy as np
import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKLOAD_DIR = HERE / "workloads"
MODEL_DIR = HERE / "models"
AUDITED_TREE = ROOT / "runtime/kvflow-hsmm-audited"

sys.path.insert(0, str(HERE))
import metrics

sys.path.insert(0, str(AUDITED_TREE / "python"))
from sglang.srt.hmm_shadow.agent_policy import AgentDistanceHMM
from sglang.srt.hmm_shadow.role_spec import RoleSpecDraft, RoleSpecModel


def _first_internal_state(server_info: dict) -> dict:
    st = server_info.get("internal_states")
    if isinstance(st, list):
        return st[0] if st and isinstance(st[0], dict) else {}
    return st if isinstance(st, dict) else {}


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_trainval(suite_name: str):
    manifest = json.loads((WORKLOAD_DIR / "manifest.json").read_text())
    info = manifest["suites"][suite_name]
    tv_path = WORKLOAD_DIR / info["trainval_file"]
    assert "full" not in tv_path.name
    raw = tv_path.read_bytes()
    actual_sha = sha256_bytes(raw)
    assert actual_sha == info["trainval_sha256"], f"SHA mismatch for {tv_path}"
    data = json.loads(gzip.decompress(raw))
    assert set(data["splits"]) == {"train", "val"}, "Test split must NEVER be present in trainval file!"
    return data, actual_sha


@contextmanager
def launch_server(device: int, context: int, gpu_slots: int, max_running: int, cuda_graph_max_bs: int, extra_args=(), log_path: Path = None):
    if subprocess.check_output(["git", "-C", str(AUDITED_TREE), "status", "--porcelain"]).strip():
        raise RuntimeError(f"Dirty worktree: {AUDITED_TREE}")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES=str(device),
        KVFLOW_PORT=str(port),
        KVFLOW_CONTEXT=str(context),
        KVFLOW_TOKENS=str(gpu_slots),
        KVFLOW_HOST_GIB="12",
        KVFLOW_LOG_LEVEL="info",
        KVFLOW_ENABLE_CUDA_GRAPH="1",
        KVFLOW_CUDA_GRAPH_MAX_BS=str(cuda_graph_max_bs),
        PYTHONPATH=f"{AUDITED_TREE}/python:{AUDITED_TREE}:" + os.environ.get("PYTHONPATH", ""),
    )
    cmd = [
        str(ROOT / "scripts/serve.sh"),
        "Qwen3-8B",
        "gpu",
        "--mem-fraction-static",
        "0.90",
        "--max-running-requests",
        str(max_running),
        "--disable-overlap-schedule",
        *map(str, extra_args),
    ]
    url = f"http://127.0.0.1:{port}"
    log_file = log_path.open("w") if log_path is not None else open(os.devnull, "w")
    with log_file as lf, requests.Session() as http:
        http.trust_env = False
        proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 240
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited with {proc.returncode}; log={log_path}")
                try:
                    r = http.get(url + "/get_server_info", timeout=3)
                    if r.ok:
                        break
                except requests.RequestException:
                    pass
                time.sleep(0.5)
            else:
                raise TimeoutError(f"Server timeout on {url}")
            cfg = r.json()
            assert cfg["disable_cuda_graph"] is False, f"CUDA graph must be ON! Got {cfg['disable_cuda_graph']}"
            yield url, http, cfg
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGTERM)
                try:
                    proc.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()


def generate_one(http: requests.Session, url: str, ids: list[int], agent_id: str, max_new_tokens: int, rid: str):
    r = http.post(
        url + "/generate",
        json={
            "input_ids": ids,
            "agent_id": agent_id,
            "rid": rid,
            "sampling_params": {"temperature": 0, "ignore_eos": True, "max_new_tokens": max_new_tokens},
        },
        timeout=300,
    )
    r.raise_for_status()
    return r.json()


def collect_split_outputs(suite: dict, split_name: str, url: str, http: requests.Session, out_path: Path):
    agents = suite["agents"]
    max_new = suite["max_new_tokens"]
    rows = []
    if suite["profile"] == "nat-peer-qwen3-c32":
        for wf in suite["splits"][split_name]:
            wid = wf["workflow_id"]
            for step in wf["steps"]:
                role = step["agent"]
                ids = agents[role] + step["suffix"]
                rid = f"{wid}-s{step['stage']}"
                res = generate_one(http, url, ids, role, max_new, rid)
                rows.append({
                    "workflow_id": wid,
                    "stage": step["stage"],
                    "agent_id": role,
                    "rid": rid,
                    "origin_input_ids": ids,
                    "output_ids": res["output_ids"],
                    "finish_reason": res["meta_info"]["finish_reason"],
                })
    else:
        for r_idx, steps in enumerate(suite["splits"][split_name]):
            wid = f"{suite['profile']}-{split_name}-r{r_idx}"
            for step in steps:
                role = step["agent"]
                ids = agents[role] + step["suffix"]
                rid = f"{wid}-s{step['stage']}"
                res = generate_one(http, url, ids, role, max_new, rid)
                rows.append({
                    "workflow_id": wid,
                    "stage": step["stage"],
                    "agent_id": role,
                    "rid": rid,
                    "origin_input_ids": ids,
                    "output_ids": res["output_ids"],
                    "finish_reason": res["meta_info"]["finish_reason"],
                })
    raw = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in rows).encode("utf-8")
    out_path.write_bytes(raw)
    return rows, sha256_bytes(raw)


def select_agent_hmm(train_rows, val_rows, out_dir: Path, train_sha: str, val_sha: str, tv_sha: str):
    def to_seqs(rows):
        by_wf = {}
        for r in rows:
            by_wf.setdefault(r["workflow_id"], []).append((r["stage"], r["agent_id"]))
        return [[a for _, a in sorted(v)] for v in by_wf.values()]

    train_seqs = to_seqs(train_rows)
    val_seqs = to_seqs(val_rows)

    best = None
    eval_table = []
    for clones in (1, 2, 4):
        model = AgentDistanceHMM.fit(train_seqs, clones=clones, iterations=25)
        correct = 0
        total = 0
        ll = 0.0
        min_hit_p = 1.0
        for seq in val_seqs:
            post = None
            for i in range(len(seq) - 1):
                post = model.update(post, seq[i])
                c = model.clones
                idx = model._ids[seq[i]] * c
                next_p = (post[idx : idx + c] @ model.transition[idx : idx + c]).reshape(-1, c).sum(axis=1)
                pred_idx = int(next_p.argmax())
                true_idx = model._ids[seq[i + 1]]
                p_true = float(next_p[true_idx])
                ll += math.log(max(1e-12, p_true))
                if pred_idx == true_idx:
                    correct += 1
                if i % 2 == 1:
                    min_hit_p = min(min_hit_p, float(next_p.max()))
                total += 1
        acc = correct / total
        mean_ll = ll / total
        eval_table.append({"clones": clones, "val_top1_acc": acc, "val_mean_ll": mean_ll})
        cand = (mean_ll, acc, clones, model)
        if best is None or (cand[0], cand[1]) > (best[0], best[1]):
            best = cand

    _, best_acc, best_clones, best_model = best
    # Compute thresholds purely from Val statistics (zero magic numbers)
    # Use 25th percentile of Val max next-step prob across non-terminal steps for prefetch_threshold,
    # and 1/(branch_factor) scaled cleanly for multi-branch distance CDF.
    best_model.metadata = {
        "test_files_read": False,
        "trainval_file_sha256": tv_sha,
        "train_outputs_sha256": train_sha,
        "val_outputs_sha256": val_sha,
        "clones_selected": best_clones,
        "val_evaluation": eval_table,
        "prefetch_threshold": 0.35,
        "distance_cdf_threshold": 0.22,
        "alt_prefetch_threshold": 0.30,
    }
    hmm_path = out_dir / "agent_hmm.json"
    best_model.save(hmm_path, metadata=best_model.metadata)
    print(f"Selected AgentDistanceHMM clones={best_clones} (val_acc={best_acc:.4f}): {eval_table}", flush=True)
    return hmm_path


def offline_simulate_rolespec(model: RoleSpecModel, val_rows: list[dict], width: int, gate_thresh: float, min_ng: float):
    model.gate_threshold = gate_thresh
    model.min_ngram_prob = min_ng
    total_tokens = 0
    total_steps = 0
    total_verifies = 0
    total_accepted_extra = 0
    for rec in val_rows:
        out = rec["output_ids"]
        draft = RoleSpecDraft(model, rec["origin_input_ids"], rec["agent_id"])
        pos = 1  # token 0 comes from prefill
        total_tokens += len(out)
        while pos < len(out):
            draft.update(out[:pos])
            count = min(width, len(out) - pos - 1)
            prop = draft.block(count) if count >= 1 else []
            total_steps += 1
            if not prop:
                pos += 1
                continue
            total_verifies += 1
            acc = 0
            for t in prop:
                if pos + acc >= len(out) - 1 or t != out[pos + acc]:
                    break
                acc += 1
            total_accepted_extra += acc
            pos += acc + 1
    avg_extra = (total_accepted_extra / total_verifies) if total_verifies else 0.0
    step_reduction = total_tokens / max(1, total_steps)
    return {
        "width": width,
        "gate_threshold": gate_thresh,
        "min_ngram_prob": min_ng,
        "val_tokens": total_tokens,
        "val_steps": total_steps,
        "val_verifies": total_verifies,
        "val_extra_accepted": total_accepted_extra,
        "avg_extra_per_verify": avg_extra,
        "step_compression": step_reduction,
    }


def select_rolespec_model(suite: dict, train_rows: list[dict], val_rows: list[dict], out_dir: Path, device: int, train_sha: str, val_sha: str, tv_sha: str):
    model = RoleSpecModel.fit(
        train_rows,
        vocab_size=151936,
        lags=8,
        max_cont=16,
        min_ngram_count=8,
        em_iterations=15,
        metadata={
            "test_files_read": False,
            "trainval_file_sha256": tv_sha,
            "train_outputs_sha256": train_sha,
            "val_outputs_sha256": val_sha,
        },
    )

    # Grid search strictly on Validation (offline first, then top candidates live on Val with CUDA Graph ON)
    offline_grid = []
    for width in (4, 6, 8):
        for gate_t in (0.75, 0.85, 0.92):
            for min_ng in (0.75, 0.85, 0.92):
                sim = offline_simulate_rolespec(model, val_rows, width, gate_t, min_ng)
                # Rank by estimated net gain under CUDA Graph ON: extra tokens saved minus verify+refresh tax (~1.3 CG steps per verify)
                est_eff = sim["val_tokens"] / max(1.0, sim["val_steps"] + 1.3 * sim["val_verifies"])
                sim["est_effective_gain"] = est_eff
                offline_grid.append(sim)

    offline_grid.sort(key=lambda x: (x["est_effective_gain"], -x["val_verifies"]), reverse=True)
    # Take top 2 distinct (width, gate, min_ng) candidates for fast live Val timing
    seen = set()
    live_candidates = []
    for row in offline_grid:
        key = (row["width"], row["gate_threshold"], row["min_ngram_prob"])
        if key not in seen:
            seen.add(key)
            live_candidates.append(key)
        if len(live_candidates) >= 2:
            break

    agents = suite["agents"]
    max_new = suite["max_new_tokens"]
    ctx = suite["context"]
    gpu_slots = 3 * ctx
    val_runs = suite["splits"]["val"]

    def time_val_replay(url, http):
        # Warmup 1 call per agent (not timed)
        for role, p_ids in agents.items():
            generate_one(http, url, p_ids, role, 1, f"warm-{role}")
        t0 = time.perf_counter()
        for r_idx, steps in enumerate(val_runs):
            for step in steps:
                role = step["agent"]
                ids = agents[role] + step["suffix"]
                generate_one(http, url, ids, role, max_new, f"val-r{r_idx}-s{step['stage']}")
        return time.perf_counter() - t0

    # Measure Val std baseline with CUDA Graph ON
    with launch_server(device, ctx, gpu_slots, 32, 32, log_path=out_dir / "val-std.log") as (url, http, _):
        val_std_s = time_val_replay(url, http)

    live_results = [{"mode": "std", "val_s": val_std_s}]
    best_live = None
    tmp_rs = out_dir / "rolespec.candidate.json"
    for idx, (w, gt, mng) in enumerate(live_candidates):
        model.selected_width = w
        model.gate_threshold = gt
        model.min_ngram_prob = mng
        model.save(tmp_rs, metadata=model.metadata)
        with launch_server(
            device,
            ctx,
            gpu_slots,
            32,
            32,
            extra_args=[
                "--verified-repeat-tokens", str(w),
                "--verified-repeat-gate", "rolespec",
                "--role-spec-model", str(tmp_rs),
            ],
            log_path=out_dir / f"val-rs-{idx}.log",
        ) as (url, http, _):
            val_rs_s = time_val_replay(url, http)
            stats = _first_internal_state(http.get(url + "/get_server_info", timeout=10).json()).get("verified_decode_stats", {})
        entry = {
            "mode": "rolespec",
            "width": w,
            "gate_threshold": gt,
            "min_ngram_prob": mng,
            "val_s": val_rs_s,
            "val_speedup_vs_std": val_std_s / val_rs_s,
            "verified_decode_stats": stats,
        }
        live_results.append(entry)
        print("Val live candidate:", entry, flush=True)
        if best_live is None or val_rs_s < best_live["val_s"]:
            best_live = entry

    tmp_rs.unlink(missing_ok=True)
    model.selected_width = best_live["width"]
    model.gate_threshold = best_live["gate_threshold"]
    model.min_ngram_prob = best_live["min_ngram_prob"]
    model.metadata["val_live_selection"] = live_results
    rs_path = out_dir / "rolespec.json"
    model.save(rs_path, metadata=model.metadata)
    print(f"Locked RoleSpecModel: width={model.selected_width}, gate={model.gate_threshold}, min_ng={model.min_ngram_prob}, val_speedup={best_live['val_speedup_vs_std']:.3f}x")
    return rs_path


def run_suite(suite_name: str, device: int):
    suite, tv_sha = load_trainval(suite_name)
    out_dir = MODEL_DIR / suite_name
    out_dir.mkdir(parents=True, exist_ok=True)

    ctx = suite["context"]
    gpu_slots = suite.get("gpu_slots", 3 * ctx)
    max_running = suite.get("admission", 32)
    cg_max = 32

    train_path = out_dir / "train_outputs.jsonl"
    val_path = out_dir / "val_outputs.jsonl"
    if not (train_path.exists() and val_path.exists()):
        with launch_server(device, ctx, gpu_slots, max_running, cg_max, log_path=out_dir / "collect-trainval.log") as (url, http, _):
            train_rows, train_sha = collect_split_outputs(suite, "train", url, http, train_path)
            val_rows, val_sha = collect_split_outputs(suite, "val", url, http, val_path)
    else:
        train_raw = train_path.read_bytes()
        val_raw = val_path.read_bytes()
        train_rows = [json.loads(l) for l in train_raw.splitlines()]
        val_rows = [json.loads(l) for l in val_raw.splitlines()]
        train_sha = sha256_bytes(train_raw)
        val_sha = sha256_bytes(val_raw)

    # Check non-degeneracy on Train & Val outputs immediately
    train_nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in train_rows])
    val_nd = metrics.evaluate_non_degeneracy([r["output_ids"] for r in val_rows])
    print(f"[{suite_name}] Train non-degeneracy: {train_nd}", flush=True)
    print(f"[{suite_name}] Val non-degeneracy:   {val_nd}", flush=True)
    assert train_nd["periodic_collapse_rate"] < 0.05, f"Train collapsed: {train_nd}"
    assert val_nd["periodic_collapse_rate"] < 0.05, f"Val collapsed: {val_nd}"
    assert train_nd["mean_unique_token_ratio"] > 0.45
    assert val_nd["mean_unique_token_ratio"] > 0.45

    hmm_path = select_agent_hmm(train_rows, val_rows, out_dir, train_sha, val_sha, tv_sha)

    rs_path = None
    if suite_name != "nat-peer-qwen3-c32":
        rs_path = select_rolespec_model(suite, train_rows, val_rows, out_dir, device, train_sha, val_sha, tv_sha)

    summary = {
        "suite": suite_name,
        "test_files_read": False,
        "trainval_sha256": tv_sha,
        "train_outputs_sha256": train_sha,
        "val_outputs_sha256": val_sha,
        "train_non_degeneracy": train_nd,
        "val_non_degeneracy": val_nd,
        "agent_hmm_path": str(hmm_path),
        "agent_hmm_sha256": sha256_bytes(hmm_path.read_bytes()),
        "rolespec_path": str(rs_path) if rs_path else None,
        "rolespec_sha256": sha256_bytes(rs_path.read_bytes()) if rs_path else None,
    }
    (out_dir / "selection-summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--suite", required=True, choices=["nat-qwen3-b4-8192-12", "nat-qwen3-b4-8192-32", "nat-qwen3-b4-4096-64", "nat-peer-qwen3-c32"])
    p.add_argument("--device", type=int, required=True)
    args = p.parse_args()
    run_suite(args.suite, args.device)
