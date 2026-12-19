#!/usr/bin/env bash
set -euo pipefail

# Turnkey resumable reproduction script for Audit v2 (Round-2 Scientific Audit & Supplementary Experiments).
# Runs purely on CPU without modifying Round-1 corridor_extended/ files or production agent_policy.py.
# Usage:
#   bash audit_v2/run_audit_v2.sh [--resume] [--workers N]

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${EXT_ROOT}"

RESUME_FLAG=""
WORKERS=8
while [[ $# -gt 0 ]]; do
  case "$1" in
    --resume) RESUME_FLAG="--resume"; shift ;;
    --workers) WORKERS="$2"; shift 2 ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

echo "[audit_v2] Working directory: ${EXT_ROOT}"
echo "[audit_v2] Workers: ${WORKERS} | Resume: ${RESUME_FLAG:-off}"

python3 audit_v2/scripts/audit_result_consistency.py --seeds 30 --workers "${WORKERS}" ${RESUME_FLAG}
python3 audit_v2/scripts/audit_first_hitting.py --seeds 20 --workers "${WORKERS}" ${RESUME_FLAG}
python3 audit_v2/scripts/verify_finite_sample_brier.py --seeds 25 --mc-trials 100000 --workers "${WORKERS}" ${RESUME_FLAG}
python3 audit_v2/scripts/diagnose_em_optimization.py --seeds 25 --workers "${WORKERS}" ${RESUME_FLAG}
python3 audit_v2/scripts/audit_extrapolation.py --seeds 20 --workers "${WORKERS}" ${RESUME_FLAG}
python3 audit_v2/scripts/eval_strong_baseline_replay.py --seeds 20 --n-train 600 --n-test-ep 120 --workers "${WORKERS}" ${RESUME_FLAG}
python3 audit_v2/scripts/audit_runtime_alignment.py ${RESUME_FLAG}
python3 audit_v2/scripts/plot_audit_figures.py

echo "[audit_v2] All scripts and figures completed successfully."
