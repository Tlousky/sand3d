#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PY="$ROOT/.venv/bin/python"

if [ ! -x "$VENV_PY" ]; then
    echo "Virtual environment not found at $ROOT/.venv." >&2
    echo "Run ./setup.sh first to install dependencies and model weights." >&2
    exit 1
fi

export HF_HOME="${HF_HOME:-$ROOT/.hf-cache}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-garbage_collection_threshold:0.8}"

if [ -z "${DUST_MODEL_PATH:-}" ]; then
    if [ ! -f "$ROOT/models/dust-research-v1-9b/model.safetensors" ] && [ ! -f "$ROOT/models/dust-research-v1-9b/model.safetensors.index.json" ]; then
        "$VENV_PY" "$ROOT/download_model.py"
    fi
fi

OPEN_BROWSER=1
FORWARD_ARGS=()
for arg in "$@"; do
    if [ "$arg" = "--no-browser" ]; then
        OPEN_BROWSER=0
    else
        FORWARD_ARGS+=("$arg")
    fi
done

if [ "$OPEN_BROWSER" -eq 1 ]; then
    exec "$VENV_PY" "$ROOT/app.py" --inbrowser "${FORWARD_ARGS[@]}"
else
    exec "$VENV_PY" "$ROOT/app.py" "${FORWARD_ARGS[@]}"
fi
