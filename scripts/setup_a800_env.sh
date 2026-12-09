#!/usr/bin/env bash
# Turnkey environment setup for A800 80GB (Linux x86_64, CUDA 12.x, Python 3.12).
#
# Usage:
#   # Option A (Recommended): create a Conda env + symlink to environment/venv
#   bash scripts/setup_a800_env.sh --conda kvflow-a800
#
#   # Option B: create a standard Python 3.12 venv at environment/venv
#   bash scripts/setup_a800_env.sh --python python3.12
#
# Environment variables (optional):
#   PIP_INDEX_URL     PyPI mirror (e.g. https://pypi.tuna.tsinghua.edu.cn/simple)
#   TORCH_INDEX_URL   PyTorch wheel index (default: https://download.pytorch.org/whl/cu128)
set -euo pipefail

ROOT=$(cd -- "$(dirname -- "$0")/.." && pwd)
CONDA_ENV=""
PYTHON_BIN="${PYTHON_BIN:-python3.12}"
PIP_INDEX_URL="${PIP_INDEX_URL:-https://pypi.tuna.tsinghua.edu.cn/simple}"
TORCH_INDEX_URL="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu128}"
VENV_DIR="$ROOT/environment/venv"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --conda) CONDA_ENV="${2:?missing conda env name}"; shift 2 ;;
        --python) PYTHON_BIN="${2:?missing python binary}"; shift 2 ;;
        --pip-index) PIP_INDEX_URL="${2:?missing pip index}"; shift 2 ;;
        --torch-index) TORCH_INDEX_URL="${2:?missing torch index}"; shift 2 ;;
        -h|--help)
            sed -n '2,15p' "$0"
            exit 0
            ;;
        *) echo "Unknown argument: $1" >&2; exit 2 ;;
    esac
done

mkdir -p "$ROOT/runtime/tmp" "$ROOT/runtime/cache/pip"
export TMPDIR="$ROOT/runtime/tmp"
export PIP_CACHE_DIR="$ROOT/runtime/cache/pip"

echo "=== KVFlow-HMM A800 80GB Environment Setup ==="
echo "Project root    : $ROOT"
echo "PyPI index      : $PIP_INDEX_URL"
echo "PyTorch index   : $TORCH_INDEX_URL"

if [[ -n "$CONDA_ENV" ]]; then
    if ! command -v conda >/dev/null 2>&1; then
        echo "ERROR: conda not found in PATH." >&2
        exit 1
    fi
    CONDA_BASE=$(conda info --base)
    # shellcheck source=/dev/null
    source "$CONDA_BASE/etc/profile.d/conda.sh"
    if ! conda env list | awk '{print $1}' | grep -qx "$CONDA_ENV"; then
        echo "[1/5] Creating conda environment '$CONDA_ENV' (Python 3.12.3)..."
        conda create -y -n "$CONDA_ENV" python=3.12.3
    else
        echo "[1/5] Reusing existing conda environment '$CONDA_ENV'..."
    fi
    conda activate "$CONDA_ENV"
    ENV_PREFIX="$CONDA_PREFIX"
    PY="$ENV_PREFIX/bin/python"
    # Link environment/venv -> conda env so environment/runtime.sh & serve.sh work unchanged
    if [[ ! -e "$VENV_DIR" ]]; then
        ln -s "$ENV_PREFIX" "$VENV_DIR"
        echo "  Linked $VENV_DIR -> $ENV_PREFIX"
    fi
else
    if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
        echo "ERROR: $PYTHON_BIN not found. Pass --conda kvflow-a800 or --python /path/to/python3.12." >&2
        exit 1
    fi
    echo "[1/5] Creating Python venv at $VENV_DIR using $PYTHON_BIN..."
    "$PYTHON_BIN" -m venv "$VENV_DIR"
    PY="$VENV_DIR/bin/python"
fi

echo "[2/5] Upgrading pip / setuptools / wheel..."
"$PY" -m pip install -i "$PIP_INDEX_URL" --upgrade pip==24.0 setuptools==80.9.0 wheel==0.45.1

echo "[3/5] Installing PyTorch 2.8.0+cu128 & torchvision 0.23.0+cu128..."
"$PY" -m pip install --index-url "$TORCH_INDEX_URL" \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128

echo "[4/5] Installing locked dependencies from environment/requirements.lock..."
# Filter out torch/torchvision (already installed from PyTorch cu128 index) and comments
REQ_FILTERED="$ROOT/runtime/tmp/requirements.a800.txt"
grep -Ev '^(#|\s*$|torch==|torchvision==|pip==|setuptools==|wheel==)' \
    "$ROOT/environment/requirements.lock" > "$REQ_FILTERED"

"$PY" -m pip install -i "$PIP_INDEX_URL" \
    --extra-index-url "$TORCH_INDEX_URL" \
    --prefer-binary \
    -r "$REQ_FILTERED"

# Install matplotlib for report/figure generation
"$PY" -m pip install -i "$PIP_INDEX_URL" matplotlib

echo "[5/5] Installing local KVFlow (SGLang) editable package & materializing git worktrees..."
"$PY" -m pip install --no-deps --no-build-isolation -e "$ROOT/source/KVFlow/python"
bash "$ROOT/scripts/setup_worktrees.sh"

echo "=== Verification ==="
"$PY" -c "import torch, transformers, sglang, flashinfer, sgl_kernel, modelscope; \
print('torch:', torch.__version__, 'cuda:', torch.version.cuda, 'avail:', torch.cuda.is_available()); \
print('transformers:', transformers.__version__, 'modelscope:', modelscope.__version__)"

echo "Done! Next step: download models with:"
echo "  $PY scripts/download_models_modelscope.py --model all --verify"
