@echo off
setlocal EnableExtensions

set "ROOT=%~dp0"
set "VENV_PY=%ROOT%.venv\Scripts\python.exe"

if not exist "%VENV_PY%" (
    echo Virtual environment not found at "%ROOT%.venv".
    echo Run setup.bat first to install dependencies and model weights.
    exit /b 1
)

if "%HF_HOME%"=="" set "HF_HOME=%ROOT%.hf-cache"
set "PYTHONUNBUFFERED=1"
if "%PYTORCH_CUDA_ALLOC_CONF%"=="" set "PYTORCH_CUDA_ALLOC_CONF=garbage_collection_threshold:0.8"

if "%DUST_MODEL_PATH%"=="" (
    if not exist "%ROOT%models\dust-research-v1-9b\model.safetensors" (
        if not exist "%ROOT%models\dust-research-v1-9b\model.safetensors.index.json" (
            "%VENV_PY%" "%ROOT%download_model.py"
            if errorlevel 1 exit /b 1
        )
    )
)

set "BROWSER_FLAG=--inbrowser"
set "APP_ARGS="
:loop_args
if "%~1"=="" goto :run_app
if /i "%~1"=="--no-browser" (
    set "BROWSER_FLAG="
) else (
    set "APP_ARGS=%APP_ARGS% "%~1""
)
shift
goto :loop_args

:run_app
"%VENV_PY%" "%ROOT%app.py" %BROWSER_FLAG% %APP_ARGS%
