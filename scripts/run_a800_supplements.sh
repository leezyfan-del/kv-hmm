#!/usr/bin/env bash
# Turnkey runner for post-main-experiment paper supplements (Questions 1-4):
#   1. Offline CPU Predictor Comparison (Role / Markov-1 / HMM-1 / Cloned HSMM / Oracle) [~2 min, CPU only]
#   2. 3-Mechanism Ablation + Raw vs Repaired KVFlow Zero-Overhead Check [~35 min, 1x A800 GPU]
#   3. Paper-Ready Statistical Summary (95% CI, paired t-test p-values, P50/P95, telemetry) [~5s, CPU only]
#
# Usage:
#   bash scripts/run_a800_supplements.sh --device 0
#   bash scripts/run_a800_supplements.sh --cpu-only     # run only steps 1 & 3 without touching GPU
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
AUDIT_DIR="$ROOT/experiments/active-hmm/audit-remediation"
DEVICE="0"
CPU_ONLY=0
PEER_REPS="10"
B1_REPS="5"
RAW_REPS="3"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --device) DEVICE="${2:?missing GPU device}"; shift 2 ;;
        --cpu-only) CPU_ONLY=1; shift ;;
        --peer-reps) PEER_REPS="${2:?missing reps}"; shift 2 ;;
        --b1-reps) B1_REPS="${2:?missing reps}"; shift 2 ;;
        --raw-reps) RAW_REPS="${2:?missing reps}"; shift 2 ;;
        -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

# shellcheck source=/dev/null
source "$ROOT/environment/runtime.sh"
PY=$(command -v python3 || command -v python)

echo "=== [1/3] Offline Predictor & Latent-History Divergence (CPU only) ==="
"$PY" "$AUDIT_DIR/eval_predictors_offline.py"

if [[ "$CPU_ONLY" -eq 0 ]]; then
    echo ""
    echo "=== [2/3] 3-Mechanism Ablation + Raw vs Repaired KVFlow Check (GPU $DEVICE) ==="
    "$PY" "$AUDIT_DIR/run_ablation_and_raw_check.py" \
        --device "$DEVICE" \
        --peer-reps "$PEER_REPS" \
        --b1-reps "$B1_REPS" \
        --raw-reps "$RAW_REPS" \
        --resume
else
    echo ""
    echo "=== [2/3] Skipped GPU ablation (--cpu-only) ==="
fi

echo ""
echo "=== [3/3] Paper-Ready Statistical & Telemetry Summary (CPU only) ==="
"$PY" "$AUDIT_DIR/summarize_paper_stats.py"

echo ""
echo "=== All supplements complete! ==="
echo "Reports:"
echo "  - $AUDIT_DIR/predictor_comparison.md"
echo "  - $AUDIT_DIR/ABLATION_REPORT.md"
echo "  - $AUDIT_DIR/PAPER_STATS_SUMMARY.md"
