#!/usr/bin/env bash
# Turnkey large-VRAM Qwen2.5-32B evaluation suite for KVFlow Opt (opt/hsmm-kvcache).
#
# Supported modes:
#   --mode pp3    3x 24GB GPUs (e.g., 3x RTX 4090, PP=3): runs Fig. 4 Qwen2.5-32B serial workflows
#                 (Pure-Cache HSMM + Adaptive Verified Decode vs Original KVFlow Baseline).
#   --mode h100   1x >=80GB GPU (H100 80GB / H200 141GB, TP=1 PP=1): runs Fig. 4 (all 8 shapes),
#                 Fig. 5 (Qwen 512/20-Task & Qwen 1024/10-Task), and Fig. 7 (Qwen 16-Task PEER).
#
# Options:
#   --all-fig4    In --mode pp3, run all 8 Fig. 4 shapes (default: fig4-4096-32-b1 only).
#   --dry-run     Print commands and run preflight checks without launching GPUs.
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/../../../.." && pwd)
if [[ -d "$ROOT/runtime/kvflow-opt-hsmm" ]]; then
    CAND="$ROOT/runtime/kvflow-opt-hsmm"
else
    CAND="$ROOT/source/KVFlow"
fi
EXPECTED_REV=$(git -C "$CAND" rev-parse HEAD)
DELIVERY_DIR="$ROOT/experiments/active-hmm/final-delivery"
PP3_VERIFIED_DIR="$ROOT/experiments/active-hmm/paper-matched/pp3-verified"
RESULTS_ROOT="$DELIVERY_DIR/large_vram/results"

MODE="pp3"
ALL_FIG4=0
DRY_RUN=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --mode) MODE="${2:?missing mode}"; shift 2 ;;
        --all-fig4) ALL_FIG4=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help)
            sed -n '2,15p' "$0"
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

echo "=== KVFlow Opt Large-VRAM Evaluation Suite ==="
echo "Workspace : $ROOT"
echo "Candidate : $CAND @ $EXPECTED_REV"
echo "Mode      : $MODE (all_fig4=$ALL_FIG4, dry_run=$DRY_RUN)"

if [[ -n "$(git -C "$CAND" status --porcelain)" ]]; then
    echo "ERROR: $CAND has uncommitted changes. Commit or stash before benchmarking." >&2
    exit 1
fi

GPU_INFO=$(nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv,noheader || true)
if [[ -z "$GPU_INFO" ]]; then
    echo "WARNING: nvidia-smi returned no GPUs." >&2
    GPU_COUNT=0
else
    echo "Detected GPUs:"
    echo "$GPU_INFO" | sed 's/^/  /'
    GPU_COUNT=$(echo "$GPU_INFO" | wc -l)
fi

source "$ROOT/environment/runtime.sh"
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

mkdir -p "$RESULTS_ROOT"

if [[ "$MODE" == "pp3" ]]; then
    if [[ "$DRY_RUN" -eq 0 && "$GPU_COUNT" -lt 3 ]]; then
        echo "ERROR: --mode pp3 requires at least 3 GPUs (detected $GPU_COUNT)." >&2
        exit 1
    fi
    if [[ "$ALL_FIG4" -eq 1 ]]; then
        PROFILES=(
            fig4-4096-32-b1 fig4-4096-32-b2
            fig4-4096-256-b1 fig4-4096-256-b2
            fig4-8192-32-b1 fig4-8192-32-b2
            fig4-8192-256-b1 fig4-8192-256-b2
        )
    else
        PROFILES=(fig4-4096-32-b1)
    fi

    for PROF in "${PROFILES[@]}"; do
        COHORT="opt-hsmm-$PROF"
        OUT_DIR="$PP3_VERIFIED_DIR/$COHORT"
        echo "--- [PP3 Fig 4] $PROF -> $OUT_DIR ---"
        if [[ -d "$OUT_DIR" && "$DRY_RUN" -eq 0 ]]; then
            echo "Skipping existing $OUT_DIR (remove directory to re-run)."
            continue
        fi
        run_cmd env PYTHONPATH="$CAND/python:$CAND:${PYTHONPATH:-}" \
            python "$PP3_VERIFIED_DIR/run.py" \
            --profile "$PROF" \
            --cohort "$COHORT" \
            --rounds 10 \
            --tokens 10240 \
            --host-gb 8 \
            --arm kvflow control graph-verified verified \
            --width 63 \
            --gate adaptive \
            --candidate-source "$CAND" \
            --candidate-revision "$EXPECTED_REV"
        run_cmd python "$PP3_VERIFIED_DIR/report.py" "$OUT_DIR"
    done

    echo ""
    echo "NOTE: Qwen 512/20-Task, Qwen 1024/10-Task, and Qwen 16-Task concurrent runs require >=80GB VRAM"
    echo "      (TP=1 PP=1 on 1x H100/H200) to enable full online HSMM + Batched Verified Decode."
    echo "      Re-run with '--mode h100' on an 80GB+ GPU node."

elif [[ "$MODE" == "h100" || "$MODE" == "a800" ]]; then
    if [[ "$DRY_RUN" -eq 0 && "$GPU_COUNT" -lt 1 ]]; then
        echo "ERROR: --mode $MODE requires >=1 GPU with >=80GB VRAM." >&2
        exit 1
    fi
    run_cmd python "$DELIVERY_DIR/large_vram/run_qwen_fig5_h100.py" \
        --suite all \
        --out "$RESULTS_ROOT/$MODE" \
        --candidate-source "$CAND" \
        --candidate-revision "$EXPECTED_REV"
else
    echo "ERROR: Unsupported --mode '$MODE' (expected pp3, h100, or a800)." >&2
    exit 2
fi

echo "--- Regenerating final tables and overlaid figures (--merge-pp3) ---"
PLOT_PY=$(command -v /root/miniconda3/bin/python3 || command -v python3)
run_cmd "$PLOT_PY" "$DELIVERY_DIR/generate_delivery.py" --merge-pp3
echo "=== Large-VRAM suite complete ==="
