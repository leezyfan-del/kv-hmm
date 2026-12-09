#!/usr/bin/env bash
# Materialize the exact clean KVFlow git worktrees required by all benchmark runners
# from source/kvflow-branches.bundle into runtime/.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
BUNDLE="$ROOT/source/kvflow-branches.bundle"
BARE_REPO="$ROOT/runtime/kvflow-repo.git"

if [[ ! -f "$BUNDLE" ]]; then
    echo "ERROR: Missing git bundle: $BUNDLE" >&2
    exit 1
fi

mkdir -p "$ROOT/runtime"

if [[ ! -d "$BARE_REPO" ]]; then
    echo "[1/2] Cloning bare KVFlow repository from bundle..."
    git clone --bare "$BUNDLE" "$BARE_REPO"
else
    echo "[1/2] Updating bare KVFlow repository from bundle..."
    git -C "$BARE_REPO" fetch "$BUNDLE" 'refs/heads/*:refs/heads/*' 'refs/tags/*:refs/tags/*'
fi

ensure_worktree() {
    local dir="$1"
    local ref="$2"
    local expected_rev="$3"

    if [[ -d "$dir" ]]; then
        local cur_rev
        cur_rev=$(git -C "$dir" rev-parse HEAD 2>/dev/null || true)
        local dirty
        dirty=$(git -C "$dir" status --porcelain 2>/dev/null || echo "dirty")
        if [[ "$cur_rev" == "$expected_rev" && -z "$dirty" ]]; then
            echo "  OK (already clean) $dir @ ${cur_rev:0:12}"
            return 0
        fi
        echo "  Recreating $dir (was ${cur_rev:0:12}, expected ${expected_rev:0:12})..."
        git -C "$BARE_REPO" worktree remove --force "$dir" 2>/dev/null || rm -rf "$dir"
    fi
    git -C "$BARE_REPO" worktree add --detach "$dir" "$ref"
    local actual_rev
    actual_rev=$(git -C "$dir" rev-parse HEAD)
    if [[ "$actual_rev" != "$expected_rev" ]]; then
        echo "ERROR: $dir checked out $actual_rev, expected $expected_rev" >&2
        exit 1
    fi
    echo "  OK $dir @ ${actual_rev:0:12}"
}

echo "[2/2] Creating clean benchmark worktrees in $ROOT/runtime/..."
ensure_worktree "$ROOT/runtime/kvflow-ab-baseline"       "kvflow-ab-baseline"        "1224da8efbd4c75ee84d20815ac171ccb25939d8"
ensure_worktree "$ROOT/runtime/kvflow-repaired-baseline" "baseline/kvflow-repaired"  "921212422b54869a9f25e2d85abe3769488fceb2"
ensure_worktree "$ROOT/runtime/kvflow-opt-hsmm"          "opt/hsmm-kvcache"          "02d2ca5672f12cd76b221feab97f50c291542cb4"
ensure_worktree "$ROOT/runtime/kvflow-hsmm-audited"      "audit/hsmm-v2"             "648af1c9270e82fadd239d5eb558da89b79bf27e"
ensure_worktree "$ROOT/runtime/kvflow-hmm-delivery"      "kvflow-hmm-delivery"       "c97fc50b9fa01a24f488b80db6ca5bd957a4d84c"

echo "All 5 KVFlow benchmark worktrees are ready and verified."
