#!/usr/bin/env bash
# Recreate the locked stack in a new prefix using this project's Python and the published wheels.
set -euo pipefail
root=$(cd -- "$(dirname -- "$0")/.." && pwd)
dest=${1:-"$root/environment/rebuilt"}
if [[ -e "$dest" ]]; then
    echo "Choose an empty environment path. Existing path: $dest" >&2
    exit 2
fi
export TMPDIR="$root/runtime/tmp" PIP_CACHE_DIR="$root/runtime/cache/pip"
mkdir -p "$TMPDIR"
"$root/environment/python/bin/python" -m venv "$dest"
python="$dest/bin/python"
direct="$root/scripts/direct.sh"
pip=("$direct" "$python" -m pip --isolated --cache-dir "$PIP_CACHE_DIR")
(cd "$root/environment" && sha256sum --check wheels.sha256)
"${pip[@]}" install --no-deps --no-index "$root"/environment/wheels/*.whl
# These two exact local-version builds are published in PyTorch's CUDA index.
"${pip[@]}" install --no-deps --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.8.0+cu128 torchvision==0.23.0+cu128
"${pip[@]}" install --no-deps --prefer-binary --find-links "$root/environment/wheels" \
    --index-url "${KVFLOW_PYPI_INDEX:-https://pypi.org/simple}" -r "$root/environment/requirements.lock"
"${pip[@]}" install --no-index --no-deps --no-build-isolation -e "$root/source/KVFlow/python"
"$python" -m pip check
