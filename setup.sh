#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$ROOT/.uv-cache}"
export HF_HOME="${HF_HOME:-$ROOT/.hf-cache}"

SKIP_DOWNLOAD=0
FORCE_CPU=0
for arg in "$@"; do
    case "$arg" in
        --skip-download) SKIP_DOWNLOAD=1 ;;
        --cpu) FORCE_CPU=1 ;;
        *)
            echo "Unknown option: $arg (supported: --skip-download, --cpu)" >&2
            exit 1
            ;;
    esac
done

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
if [ "$OS_NAME" = "Darwin" ] && [ "$ARCH_NAME" != "arm64" ]; then
    echo "Error: bpy 5.2.5 only ships macOS wheels for Apple Silicon arm64." >&2
    exit 1
fi

VENV_PY="$ROOT/.venv/bin/python"

if command -v uv >/dev/null 2>&1; then
    if [ ! -x "$VENV_PY" ]; then
        echo "Creating Python 3.13 virtual environment with uv..."
        uv venv --python 3.13 "$ROOT/.venv"
    fi
    INSTALLER=(uv pip install --python "$VENV_PY")
else
    if [ ! -x "$VENV_PY" ]; then
        if command -v python3.13 >/dev/null 2>&1; then
            echo "Creating Python 3.13 virtual environment with python3.13..."
            python3.13 -m venv "$ROOT/.venv"
        else
            echo "Error: Python 3.13 or uv is required because bpy 5.2.5 ships Python 3.13 wheels." >&2
            echo "Install uv with: curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
            exit 1
        fi
    fi
    "$VENV_PY" -m pip install --upgrade pip
    INSTALLER=("$VENV_PY" -m pip install)
fi

"$VENV_PY" -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)" || {
    echo "Error: $ROOT/.venv is not Python 3.13. Remove .venv and re-run ./setup.sh." >&2
    exit 1
}

if [ "$OS_NAME" = "Linux" ] && [ "$ARCH_NAME" = "x86_64" ] && [ "$FORCE_CPU" -eq 0 ] && command -v nvidia-smi >/dev/null 2>&1; then
    echo "Installing Dust3D Studio dependencies for Linux CUDA..."
    "${INSTALLER[@]}" -r "$ROOT/requirements.txt"
elif [ "$OS_NAME" = "Darwin" ]; then
    echo "Installing Dust3D Studio dependencies for macOS Apple Silicon..."
    "${INSTALLER[@]}" -r "$ROOT/requirements.txt"
else
    echo "Installing Dust3D Studio dependencies in CPU mode..."
    "${INSTALLER[@]}" --index-url https://download.pytorch.org/whl/cpu "torch>=2.6.0" "torchvision>=0.21.0"
    "${INSTALLER[@]}" \
        "transformers==5.27.1" \
        "accelerate==1.16.0" \
        "safetensors==0.8.0" \
        "huggingface-hub==2.7.0" \
        "gradio==6.33.1" \
        "sand3d==1.7.0" \
        "bpy==5.2.5" \
        "trimesh==5.2.2" \
        "pillow==13.0.0" \
        "numpy==2.5.5" \
        "psutil==7.2.2" \
        "pytest==9.2.0"
fi

if [ "$SKIP_DOWNLOAD" -eq 0 ] && [ -z "${DUST_MODEL_PATH:-}" ]; then
    echo "Verifying Sandflow Dust 9B weights and kernel caches..."
    "$VENV_PY" "$ROOT/download_model.py"
fi

echo "Setup complete. Run ./start.sh to launch Dust3D Studio in your default browser."
