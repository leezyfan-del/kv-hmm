#!/usr/bin/env bash
# Turnkey pending-experiments runner for NVIDIA A800 80GB (single-GPU or multi-GPU).
#
# Usage:
#   # 1. Dry-run preflight check (does not launch GPUs)
#   bash scripts/run_a800_experiments.sh --suite all --dry-run
#
#   # 2. Run pending Audit-Remediation benchmarks (Qwen3-8B + Llama-3.1-8B, CUDA Graph ON, 10 reps)
#   bash scripts/run_a800_experiments.sh --suite audit --device 0 --reps 10
#
#   # 3. Run pending Large-VRAM Qwen2.5-32B benchmarks (1x A800 80GB, TP=1 PP=1: Fig 4 + Fig 5 + Fig 7)
#   bash scripts/run_a800_experiments.sh --suite qwen32b --device 0
#
#   # 4. Run everything sequentially (unit tests -> audit -> qwen32b)
#   bash scripts/run_a800_experiments.sh --suite all --device 0 --reps 10
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
SUITE="all"
DEVICE="0"
REPS="10"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --suite) SUITE="${2:?missing suite (audit|qwen32b|all)}"; shift 2 ;;
        --device) DEVICE="${2:?missing GPU device index}"; shift 2 ;;
        --reps) REPS="${2:?missing reps}"; shift 2 ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,16p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

run_cmd() {
    echo "+ $*"
    if [[ "$DRY_RUN" -eq 0 ]]; then
        "$@"
    fi
}

echo "=== KVFlow-HMM A800 80GB Experiment Runner ==="
echo "Root    : $ROOT"
echo "Suite   : $SUITE"
echo "Device  : GPU $DEVICE"
echo "Reps    : $REPS"
echo "Dry-run : $DRY_RUN"

# Ensure worktrees exist and are clean
run_cmd bash "$ROOT/scripts/setup_worktrees.sh"

# Activate runtime environment
# shellcheck source=/dev/null
source "$ROOT/environment/runtime.sh"
PY=$(command -v python3 || command -v python)

echo "Python  : $PY"
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader || true

run_audit() {
    local AUDIT_DIR="$ROOT/experiments/active-hmm/audit-remediation"
    echo ""
    echo ">>> [Audit 1/3] Running CPU component unit tests..."
    run_cmd "$PY" "$AUDIT_DIR/test_audit_components.py"

    echo ""
    echo ">>> [Audit 2/3] Running interleaved $REPS-rep benchmarks (CUDA Graph ON, --resume)..."
    run_cmd "$PY" "$AUDIT_DIR/run_benchmarks.py" \
        --device "$DEVICE" \
        --reps "$REPS" \
        --resume \
        --suites \
            nat-qwen3-b4-8192-32 \
            nat-qwen3-b4-4096-64 \
            nat-peer-qwen3-c32 \
            fig5-llama-1024-c64 \
            fig4-8192-32-b2 \
            fig7-128

    echo ""
    echo ">>> [Audit 3/3] Running automatic audit verification & report generation..."
    run_cmd "$PY" "$AUDIT_DIR/audit_verify.py"
    run_cmd "$PY" "$AUDIT_DIR/generate_report.py"
}

run_qwen32b() {
    local LV_SCRIPT="$ROOT/experiments/active-hmm/final-delivery/large_vram/run_large_vram_experiments.sh"
    echo ""
    echo ">>> [Qwen2.5-32B 80GB] Running Fig 4 (8 shapes) + Fig 5 (20/10-Task) + Fig 7 (16-Task PEER)..."
    if [[ "$DRY_RUN" -eq 1 ]]; then
        CUDA_VISIBLE_DEVICES="$DEVICE" bash "$LV_SCRIPT" --mode a800 --dry-run
    else
        CUDA_VISIBLE_DEVICES="$DEVICE" bash "$LV_SCRIPT" --mode a800
    fi
}

case "$SUITE" in
    audit)
        run_audit
        ;;
    qwen32b)
        run_qwen32b
        ;;
    all)
        run_audit
        run_qwen32b
        ;;
    *)
        echo "ERROR: Invalid --suite '$SUITE' (expected audit, qwen32b, or all)" >&2
        exit 2
        ;;
esac

echo ""
echo "=== All requested A800 80GB experiments finished! ==="
