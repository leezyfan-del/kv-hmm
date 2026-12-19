#!/usr/bin/env bash
# Turnkey reproducible runner for the extended shared-corridor study.
# Supports --resume and subset selection: --only test|exp1|exp2|theory|exp3|exp4|runtime|fh|plot|all
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")" && pwd)
PY=$(command -v python3 || command -v python)
ONLY="all"
RESUME_FLAG=""
WORKERS="10"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --only) ONLY="${2:?missing target}"; shift 2 ;;
    --resume) RESUME_FLAG="--resume"; shift ;;
    --workers) WORKERS="${2:?missing workers}"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 2 ;;
  esac
done

mkdir -p "$ROOT/results" "$ROOT/figures" "$ROOT/reports"

# Record runtime environment & dependency versions
"$PY" - <<EOF > "$ROOT/results/environment.json"
import json, platform, sys, numpy, matplotlib, os
print(json.dumps({
    "python": sys.version,
    "platform": platform.platform(),
    "cpu_count": os.cpu_count(),
    "numpy": numpy.__version__,
    "matplotlib": matplotlib.__version__,
}, indent=2))
EOF

run_step() {
  local name="$1"; shift
  if [[ "$ONLY" == "all" || "$ONLY" == "$name" ]]; then
    echo "=== Running [$name] ==="
    "$@"
  fi
}

run_step test    "$PY" "$ROOT/scripts/test_corridor_core.py"
run_step exp1    "$PY" "$ROOT/scripts/eval_corridor_extended.py" --seeds 30 --n-test 1000 --restarts 10 --iters 150 --workers "$WORKERS" $RESUME_FLAG
run_step exp2    "$PY" "$ROOT/scripts/eval_clone_ablation.py" --seeds 20 --n-test 1000 --restarts 10 --iters 150 --workers "$WORKERS" $RESUME_FLAG
run_step theory  "$PY" "$ROOT/scripts/verify_corridor_theory.py" --seeds 20 $RESUME_FLAG
run_step exp3    "$PY" "$ROOT/scripts/eval_em_restarts.py" --seeds 30 --n-test 1000 --iters 150 --workers "$WORKERS" $RESUME_FLAG
run_step exp4    "$PY" "$ROOT/scripts/eval_mixed_corridors.py" --seeds 20 --n-train 600 --n-test 1000 --restarts 10 --iters 150 --workers "$WORKERS" $RESUME_FLAG
run_step runtime "$PY" "$ROOT/scripts/benchmark_runtime.py" --reps 2000 $RESUME_FLAG
run_step fh      "$PY" "$ROOT/scripts/eval_first_hitting.py" --seeds 20 --n-train 600 --n-test 1000 --restarts 10 --iters 150 --workers "$WORKERS" $RESUME_FLAG
run_step plot    "$PY" "$ROOT/scripts/plot_results.py"

echo "=== Corridor Extended Suite Complete ==="
