#!/usr/bin/env bash
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
source "$root/environment/runtime.sh"
source "$root/configs/rtx4090.env"
model=${1:-Meta-Llama-3.1-8B}
mode=${2:-kvflow}
if [[ ! -s "$root/models/$model/model.safetensors.index.json" ]]; then
    echo "Missing local model index for $model" >&2
    exit 2
fi
flags=(--host 127.0.0.1 --port "$KVFLOW_PORT" --model-path "$root/models/$model"
       --dtype bfloat16 --context-length "$KVFLOW_CONTEXT" --max-total-tokens "$KVFLOW_TOKENS"
       --max-running-requests 8 --chunked-prefill-size 1024 --random-seed 2025
       --mem-fraction-static 0.94 --skip-server-warmup --disable-cuda-graph --attention-backend triton
       --prefill-attention-backend triton --decode-attention-backend flashinfer
       --sampling-backend pytorch --grammar-backend none --log-level "$KVFLOW_LOG_LEVEL")
case "$model" in
    Meta-Llama-3.1-8B|Qwen3-8B) export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0} ;;
    Qwen2.5-32B)
        export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1,2}
        export SGLANG_PP_LAYER_PARTITION=21,22,21
        flags+=(--pp-size 3)
        ;;
    *) echo "Unknown model $model" >&2; exit 2 ;;
esac
case "$mode" in
    kvflow)
        flags+=(--enable-hierarchical-cache --hicache-size "$KVFLOW_HOST_GIB" --hicache-write-policy write_through
                --enable-holding --evict-pri-level 4 --load-ahead-step 1 --disable-lr-pf)
        ;;
    hicache)
        flags+=(--enable-hierarchical-cache --hicache-size "$KVFLOW_HOST_GIB" --hicache-write-policy write_through --disable-prefetch)
        ;;
    gpu) flags+=(--disable-prefetch) ;;
    *) echo "Expected kvflow, hicache, or gpu" >&2; exit 2 ;;
esac
exec "$root/environment/venv/bin/python" -m sglang.launch_server "${flags[@]}" "${@:3}"
