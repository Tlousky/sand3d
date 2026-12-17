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
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-max_split_size_mb:512}"

if [ -z "${DUST_MODEL_PATH:-}" ]; then
    if [ ! -f "$ROOT/models/dust-research-v1-9b/model.safetensors" ] && [ ! -f "$ROOT/models/dust-research-v1-9b/model.safetensors.index.json" ]; then
        "$VENV_PY" "$ROOT/download_model.py"
    fi
fi

exec "$VENV_PY" "$ROOT/app.py" --inbrowser "$@"
