#!/usr/bin/env python3
"""Download all required KVFlow-HMM models from ModelScope (pinned revisions).

Usage:
    python scripts/download_models_modelscope.py --model all --verify
    python scripts/download_models_modelscope.py --model Qwen3-8B
    python scripts/download_models_modelscope.py --model Meta-Llama-3.1-8B Qwen2.5-32B
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
LOCK_FILE = ROOT / "configs/models.lock.json"

SHORT_NAME_TO_REPO = {
    "Qwen3-8B": "Qwen/Qwen3-8B",
    "Meta-Llama-3.1-8B": "LLM-Research/Meta-Llama-3.1-8B",
    "Qwen2.5-32B": "Qwen/Qwen2.5-32B",
}


def load_lock():
    return {entry["repo"]: entry for entry in json.loads(LOCK_FILE.read_text())}


def verify_model(entry: dict) -> tuple[int, int]:
    local_dir = ROOT / "models" / entry["repo"].split("/")[-1]
    ok = 0
    total = len(entry["files"])
    for spec in entry["files"]:
        path = local_dir / spec["path"]
        if not path.is_file():
            print(f"  [MISSING] {path}")
            continue
        if path.stat().st_size != spec["bytes"]:
            print(f"  [SIZE MISMATCH] {path}: got {path.stat().st_size}, expected {spec['bytes']}")
            continue
        with path.open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != spec["sha256"]:
            print(f"  [SHA256 MISMATCH] {path}: got {digest[:12]}, expected {spec['sha256'][:12]}")
            continue
        ok += 1
    return ok, total


def download_one(entry: dict, use_pinned_revision: bool = True):
    # Ensure ModelScope can reach the internet even if runtime.sh set offline env vars
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "MODELSCOPE_OFFLINE"):
        os.environ.pop(key, None)

    try:
        from modelscope.hub.snapshot_download import snapshot_download
    except ImportError as exc:
        raise SystemExit(
            "ERROR: modelscope is not installed. Run `pip install modelscope==1.31.0` first."
        ) from exc

    repo = entry["repo"]
    revision = entry["revision"] if use_pinned_revision else None
    local_name = repo.split("/")[-1]
    local_dir = ROOT / "models" / local_name
    local_dir.mkdir(parents=True, exist_ok=True)

    # Only download the exact inference files listed in models.lock.json
    # (avoids downloading duplicate Meta original/ checkpoints in Llama-3.1-8B).
    allow_patterns = [spec["path"] for spec in entry["files"]]

    print(f"\n=== Downloading {repo} ===")
    print(f"  Revision  : {revision or 'master'}")
    print(f"  Local dir : {local_dir}")
    print(f"  Files     : {len(allow_patterns)}")

    snapshot_download(
        model_id=repo,
        revision=revision,
        local_dir=str(local_dir),
        allow_patterns=allow_patterns,
    )
    print(f"  Finished downloading {repo} -> {local_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        nargs="+",
        default=["all"],
        help="Model short names (Qwen3-8B, Meta-Llama-3.1-8B, Qwen2.5-32B), ModelScope repos, or 'all'",
    )
    parser.add_argument(
        "--latest-revision",
        action="store_true",
        help="Use default master revision instead of the pinned revision in configs/models.lock.json",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Verify every downloaded file's size and SHA-256 against configs/models.lock.json",
    )
    parser.add_argument(
        "--verify-only",
        action="store_true",
        help="Only verify existing local files without downloading",
    )
    args = parser.parse_args()

    lock = load_lock()
    if "all" in args.model:
        # Download 8B models first, then 32B
        repos = ["Qwen/Qwen3-8B", "LLM-Research/Meta-Llama-3.1-8B", "Qwen/Qwen2.5-32B"]
    else:
        repos = []
        for m in args.model:
            repo = SHORT_NAME_TO_REPO.get(m, m)
            if repo not in lock:
                parser.error(f"Unknown model '{m}'. Choose from: {list(SHORT_NAME_TO_REPO)} or 'all'")
            repos.append(repo)

    for repo in repos:
        entry = lock[repo]
        if not args.verify_only:
            download_one(entry, use_pinned_revision=not args.latest_revision)
        if args.verify or args.verify_only:
            print(f"Verifying SHA-256 for {repo}...")
            ok, total = verify_model(entry)
            print(f"  Verified {ok}/{total} files for {repo}")
            if ok != total:
                sys.exit(1)

    print("\nAll requested models are ready.")


if __name__ == "__main__":
    main()
