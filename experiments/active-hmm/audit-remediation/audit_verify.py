"""Automated audit verification gate for KVFlow-HSMM remediation artifacts."""
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORKLOAD_DIR = HERE / "workloads"
MODEL_DIR = HERE / "models"
RUNS_DIR = HERE / "runs"

sys.path.insert(0, str(HERE))
import metrics


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def verify_all(expected_reps: int = 10, fig5_min_reps: int = 5) -> dict:
    failures = []
    checks = []

    def check(name: str, ok: bool, detail: str = ""):
        checks.append({"check": name, "passed": bool(ok), "detail": detail})
        if not ok:
            failures.append(f"{name}: {detail}")

    # 1. Clean git worktrees
    worktree_heads = {}
    for label, path in [
        ("kvflow-ab-baseline", ROOT / "runtime/kvflow-ab-baseline"),
        ("kvflow-repaired-baseline", ROOT / "runtime/kvflow-repaired-baseline"),
        ("kvflow-hsmm-audited", ROOT / "runtime/kvflow-hsmm-audited"),
    ]:
        dirty = subprocess.check_output(["git", "-C", str(path), "status", "--porcelain"], text=True).strip()
        head = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
        worktree_heads[str(path)] = head
        check(f"git_clean_{label}", dirty == "", f"head={head}, dirty={dirty!r}")

    # 2. Disjoint FinQA split & manifest SHA-256 + test_files_read == False
    manifest = json.loads((WORKLOAD_DIR / "manifest.json").read_text())
    finqa_lines = (ROOT / "datasets/peer/v20240704/FinQA.jsonl").read_bytes().splitlines()
    questions = [json.loads(l)["text"] for l in finqa_lines]
    check("finqa_count_100", len(questions) == 100 and len(set(questions)) == 100, f"n={len(questions)}")

    for sname, info in manifest["suites"].items():
        full_raw = (WORKLOAD_DIR / info["full_file"]).read_bytes()
        tv_raw = (WORKLOAD_DIR / info["trainval_file"]).read_bytes()
        check(f"sha_full_{sname}", sha256_bytes(full_raw) == info["full_sha256"], info["full_sha256"][:12])
        check(f"sha_tv_{sname}", sha256_bytes(tv_raw) == info["trainval_sha256"], info["trainval_sha256"][:12])
        full = json.loads(gzip.decompress(full_raw))
        tv = json.loads(gzip.decompress(tv_raw))
        check(f"tv_excludes_test_{sname}", "test" not in tv["splits"], str(list(tv["splits"])))
        tr_idx = set(full["split_indices"]["train"])
        va_idx = set(full["split_indices"]["val"])
        te_idx = set(full["split_indices"]["test"])
        disjoint = not (tr_idx & va_idx) and not (tr_idx & te_idx) and not (va_idx & te_idx)
        check(f"split_disjoint_{sname}", disjoint and tr_idx == set(range(30)) and va_idx == set(range(30, 45)) and te_idx == set(range(45, 100)),
              f"train={len(tr_idx)}, val={len(va_idx)}, test={len(te_idx)}")

        mdir = MODEL_DIR / sname
        for mfile in ("agent_hmm.json", "rolespec.json", "selection-summary.json"):
            mp = mdir / mfile
            if mfile == "rolespec.json" and sname == "nat-peer-qwen3-c32":
                continue
            if not mp.exists():
                check(f"model_exists_{sname}_{mfile}", False, "missing")
                continue
            mdata = json.loads(mp.read_text())
            tfr = mdata.get("test_files_read") if mfile == "selection-summary.json" else (mdata.get("metadata") or {}).get("test_files_read")
            check(f"test_files_read_false_{sname}_{mfile}", tfr is False, f"test_files_read={tfr}")

    # 3. Verify all benchmark runs
    expected_suites = [
        ("nat-qwen3-b4-8192-12", True, True),
        ("nat-qwen3-b4-8192-32", True, True),
        ("nat-qwen3-b4-4096-64", True, True),
        ("nat-peer-qwen3-c32", True, False),
        ("fig5-llama-1024-c64", False, False),
        ("fig4-8192-32-b2", False, True),
        ("fig7-128", False, False),
    ]

    for sname, is_qwen_nat, is_b1 in expected_suites:
        sdir = RUNS_DIR / sname
        if not sdir.exists():
            check(f"suite_exists_{sname}", False, "missing runs directory")
            continue

        rep_dirs = sorted(p for p in sdir.glob("rep-*") if p.is_dir())
        req_reps = fig5_min_reps if sname == "fig5-llama-1024-c64" else expected_reps
        check(f"reps_count_{sname}", len(rep_dirs) >= req_reps if sname == "fig5-llama-1024-c64" else len(rep_dirs) == req_reps,
              f"found {len(rep_dirs)} reps (expected {req_reps})")

        for rdir in rep_dirs:
            arm_dirs = [p for p in sorted(rdir.iterdir()) if p.is_dir()]
            for adir in arm_dirs:
                sum_p = adir / "summary.json"
                cfg_p = adir / "server-config.json"
                if not sum_p.exists() or not cfg_p.exists():
                    check(f"files_{sname}_{rdir.name}_{adir.name}", False, "missing summary or server-config")
                    continue
                summ = json.loads(sum_p.read_text())
                cfg = json.loads(cfg_p.read_text())
                check(f"cuda_graph_{sname}_{rdir.name}_{adir.name}",
                      cfg.get("disable_cuda_graph") is False and summ.get("disable_cuda_graph") is False and summ.get("telemetry", {}).get("capture_cuda_graph_seen") is True,
                      f"disable_cuda_graph={cfg.get('disable_cuda_graph')}")
                stree = summ.get("source_tree")
                if stree in worktree_heads:
                    check(f"commit_match_{sname}_{rdir.name}_{adir.name}",
                          summ.get("source_commit") == worktree_heads[stree],
                          f"{summ.get('source_commit')} vs {worktree_heads[stree]}")
                if is_qwen_nat:
                    nd = summ.get("non_degeneracy") or {}
                    ok_nd = (
                        nd.get("periodic_collapse_rate", 1.0) < 0.05
                        and nd.get("mean_unique_token_ratio", 0.0) > 0.45
                        and nd.get("corpus_distinct_4", 0.0) > 0.35
                    )
                    check(f"non_degeneracy_{sname}_{rdir.name}_{adir.name}", ok_nd, str(nd))

            if is_b1:
                par_p = rdir / "parity.json"
                if not par_p.exists():
                    check(f"parity_exists_{sname}_{rdir.name}", False, "missing parity.json")
                else:
                    par = json.loads(par_p.read_text())
                    all_100 = all(v.get("exact_requests") == 100 and v.get("total") == 100 for v in par.values())
                    check(f"parity_100_{sname}_{rdir.name}", all_100, str({k: v.get("exact_requests") for k, v in par.items()}))

        if sname == "fig5-llama-1024-c64":
            par_p = sdir / "b1-parity-40/parity.json"
            if par_p.exists():
                par = json.loads(par_p.read_text())
                check("fig5_b1_parity_40", all(v.get("exact_requests") == 40 for v in par.values()), str(par))
            else:
                check("fig5_b1_parity_40", False, "missing b1-parity-40/parity.json")
        if sname == "nat-peer-qwen3-c32":
            par_p = sdir / "b1-parity-32/parity.json"
            if par_p.exists():
                par = json.loads(par_p.read_text())
                check("peer_c32_b1_parity_32", all(v.get("exact_requests") == 32 for v in par.values()), str(par))
            else:
                check("peer_c32_b1_parity_32", False, "missing b1-parity-32/parity.json")

    return {
        "total_checks": len(checks),
        "passed_checks": sum(1 for c in checks if c["passed"]),
        "failed_checks": len(failures),
        "failures": failures,
        "worktree_heads": worktree_heads,
        "checks": checks,
    }


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reps", type=int, default=10)
    p.add_argument("--fig5-min-reps", type=int, default=5)
    args = p.parse_args()
    report = verify_all(expected_reps=args.reps, fig5_min_reps=args.fig5_min_reps)
    print(f"Audit verification: {report['passed_checks']}/{report['total_checks']} passed, {report['failed_checks']} failed.")
    for f in report["failures"]:
        print("  FAIL:", f)
    sys.exit(0 if report["failed_checks"] == 0 else 1)
