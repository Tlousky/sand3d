@echo off
setlocal EnableExtensions

set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Virtual environment not found at "%ROOT%.venv".
    echo Run setup.bat first to install dependencies and model weights.
    exit /b 1
)

set "HF_HOME=%ROOT%.hf-cache"
set "PYTHONUNBUFFERED=1"
set "PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:512"

if "%DUST_MODEL_PATH%"=="" (
    if not exist "%ROOT%models\dust-research-v1-9b\model.safetensors" (
        if not exist "%ROOT%models\dust-research-v1-9b\model.safetensors.index.json" (
            "%VENV_PY%" "%ROOT%download_model.py"
            if errorlevel 1 exit /b 1
        )
    )
)

"%VENV_PY%" "%ROOT%app.py" --inbrowser %*
