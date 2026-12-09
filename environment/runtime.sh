# Source from bash to activate the project environment with local caches.
KVFLOW_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
export KVFLOW_ROOT
if [[ -f "${KVFLOW_VENV:-$KVFLOW_ROOT/environment/venv}/bin/activate" ]]; then
    source "${KVFLOW_VENV:-$KVFLOW_ROOT/environment/venv}/bin/activate"
fi
export CUDA_HOME=${CUDA_HOME:-/usr/local/cuda}
export PATH="$CUDA_HOME/bin:$PATH"
export XDG_CACHE_HOME="$KVFLOW_ROOT/runtime/cache"
export HF_HOME="$XDG_CACHE_HOME/huggingface" MODELSCOPE_CACHE="$XDG_CACHE_HOME/modelscope"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export TORCH_HOME="$XDG_CACHE_HOME/torch" TORCH_EXTENSIONS_DIR="$XDG_CACHE_HOME/torch-extensions"
export TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor" TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton"
export CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda" FLASHINFER_WORKSPACE_BASE="$KVFLOW_ROOT/runtime"
export OUTLINES_CACHE_DIR="$XDG_CACHE_HOME/outlines" TIKTOKEN_CACHE_DIR="$XDG_CACHE_HOME/tiktoken"
export NUMBA_CACHE_DIR="$XDG_CACHE_HOME/numba" MPLCONFIGDIR="$XDG_CACHE_HOME/matplotlib"
export UV_CACHE_DIR="$XDG_CACHE_HOME/uv" PIP_CACHE_DIR="$XDG_CACHE_HOME/pip"
export TMPDIR="$KVFLOW_ROOT/runtime/tmp" TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$KVFLOW_ROOT/source/KVFlow${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONNOUSERSITE=1
export NO_PROXY='*' no_proxy='*'
unset http_proxy https_proxy all_proxy ftp_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY FTP_PROXY
mkdir -p "$TMPDIR"
