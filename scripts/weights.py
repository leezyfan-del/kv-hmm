"""Download the pinned ModelScope inference files, or verify the snapshots offline."""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[1]


def check_file(path, spec):
    if not path.is_file() or path.stat().st_size != spec["bytes"]:
        return False
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest() == spec["sha256"]


def materialize(model, spec, offline):
    locks = ROOT / "runtime/locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / spec["sha256"]).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_SH if offline else fcntl.LOCK_EX)
        fetch_or_check(model, spec, offline)


def fetch_or_check(model, spec, offline):
    repo = model["repo"]
    name = spec["path"]
    target = ROOT / "models" / repo.split("/")[-1] / name
    if not check_file(target, spec):
        if offline:
            raise RuntimeError(f"Missing or mismatched file: {target}")
        target.parent.mkdir(parents=True, exist_ok=True)
        direct = str(ROOT / "scripts/direct.sh")
        aria_dir = ROOT / "environment/tools/aria2/usr"
        aria = aria_dir / "bin/aria2c"
        use_aria = name.endswith(".safetensors") and aria.is_file()
        # aria2 partials may contain non-contiguous ranges; only aria2 can resume them.
        part = target.with_name(target.name + (".part" if use_aria else ".curl.part"))
        control = part.with_name(part.name + ".aria2")
        if not control.exists() and part.exists() and part.stat().st_size >= spec["bytes"]:
            if check_file(part, spec):
                part.replace(target)
                return
            part.unlink()
        env = None
        if use_aria:
            url = f"https://modelscope.cn/api/v1/models/{repo}/repo?Revision={model['revision']}&FilePath={quote(name)}"
            env = dict(os.environ, LD_LIBRARY_PATH=str(aria_dir / "lib/x86_64-linux-gnu"))
            cmd = [direct, str(aria), "--no-conf", "--all-proxy=", "--no-proxy=*",
                   "--file-allocation=none", "--continue=true", "--auto-file-renaming=false",
                   "--max-tries=30", "--retry-wait=2", "--timeout=35", "--connect-timeout=12",
                   "--max-connection-per-server=8", "--split=8", "--min-split-size=8M",
                   "--summary-interval=0", "--show-console-readout=false", "--console-log-level=warn", "--download-result=hide",
                   "--dir", str(part.parent), "--out", part.name, url]
        else:
            url = f"https://modelscope.cn/models/{repo}/resolve/{model['revision']}/{quote(name)}"
            cmd = [direct, "curl", "--disable", "--noproxy", "*", "--fail", "--location",
                   "--silent", "--show-error", "--retry", "8", "--retry-all-errors",
                   "--connect-timeout", "12", "--speed-limit", "1024", "--speed-time", "35"]
            if name.endswith(".safetensors"):
                cmd += ["--continue-at", "-"]
            cmd += ["--output", str(part), url]
        for attempt in range(2):
            subprocess.run(cmd, check=True, env=env)
            if check_file(part, spec):
                break
            if attempt:
                raise RuntimeError(f"Size or SHA-256 mismatch: {part}")
            part.unlink(missing_ok=True)
            control.unlink(missing_ok=True)
        os.replace(part, target)
    print(f"OK {repo}/{name} {spec['bytes']} bytes\n", end="", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--model", help="select one pinned ModelScope owner/name")
    args = parser.parse_args()
    models = json.loads((ROOT / "configs/models.lock.json").read_text())
    models.sort(key=lambda model: model["repo"].endswith("32B"))
    if args.model:
        models = [model for model in models if model["repo"] == args.model]
        if not models:
            parser.error("unknown model")
    with concurrent.futures.ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(materialize, model, spec, args.verify_only)
                for model in models for spec in model["files"]]
        for job in concurrent.futures.as_completed(jobs):
            job.result()
    print(f"Verified {len(jobs)} files in {len(models)} snapshots.")


if __name__ == "__main__":
    main()
