"""Restore the source history and the pinned checkouts used by the experiments."""

import csv
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "source/KVFlow"
BUNDLE = ROOT / "source/kvflow-history.bundle"


def git(*args, cwd=ROOT, **kwargs):
    return subprocess.run(["git", *args], cwd=cwd, check=True, **kwargs)


def main():
    with (ROOT / "source/kvflow-worktrees.tsv").open(newline="") as manifest:
        worktrees = list(csv.DictReader(manifest, delimiter="\t"))

    if not (SOURCE / ".git").exists():
        source_entry = next(row for row in worktrees if ROOT / row["path"] == SOURCE)
        with TemporaryDirectory(dir=SOURCE) as temporary:
            git_dir = Path(temporary) / "history.git"
            git("clone", "--quiet", "--bare", BUNDLE, git_dir)
            git(f"--git-dir={git_dir}", "config", "core.bare", "false")
            git(f"--git-dir={git_dir}", f"--work-tree={SOURCE}",
                "read-tree", source_entry["revision"])
            git_dir.rename(SOURCE / ".git")

    for row in worktrees:
        path = ROOT / row["path"]
        revision = row["revision"]
        if (path / ".git").exists():
            head = git("rev-parse", "HEAD", cwd=path, capture_output=True, text=True)
            if head.stdout.strip() != revision:
                raise SystemExit(f"{path} already exists at {head.stdout.strip()}, expected {revision}")
            continue
        git("worktree", "add", "--quiet", "--detach", path, revision, cwd=SOURCE)
        if row["snapshot"] != revision:
            patch = git("diff", "--binary", "--no-ext-diff", revision, row["snapshot"],
                        cwd=SOURCE, capture_output=True).stdout
            git("apply", "--whitespace=nowarn", cwd=path, input=patch)


if __name__ == "__main__":
    main()
