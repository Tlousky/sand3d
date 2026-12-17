@echo off
setlocal EnableExtensions

set "ROOT=%~dp0"
set "UV_CACHE_DIR=%ROOT%.uv-cache"
set "HF_HOME=%ROOT%.hf-cache"
set "SKIP_DOWNLOAD=0"

:parse_args
if "%~1"=="" goto :after_args
if /i "%~1"=="--skip-download" set "SKIP_DOWNLOAD=1"
shift
goto :parse_args
:after_args

where uv >nul 2>nul
if %errorlevel%==0 (
    if not exist "%ROOT%.venv\Scripts\python.exe" (
        echo Creating Python 3.13 virtual environment with uv...
        uv venv --python 3.13 "%ROOT%.venv"
        if errorlevel 1 exit /b 1
    )
    echo Installing Dust3D Studio dependencies...
    uv pip install --python "%ROOT%.venv\Scripts\python.exe" -r "%ROOT%requirements.txt"
    if errorlevel 1 exit /b 1
) else (
    if not exist "%ROOT%.venv\Scripts\python.exe" (
        where py >nul 2>nul
        if %errorlevel%==0 (
            echo Creating Python 3.13 virtual environment with py -3.13...
            py -3.13 -m venv "%ROOT%.venv"
            if errorlevel 1 (
                echo Python 3.13 is required for bpy 5.2.5. Install uv or Python 3.13 and re-run setup.bat.
                exit /b 1
            )
        ) else (
            python -c "import sys; raise SystemExit(0 if sys.version_info[:2] == (3, 13) else 1)" >nul 2>nul
            if errorlevel 1 (
                echo Python 3.13 is required for bpy 5.2.5. Install uv or Python 3.13 and re-run setup.bat.
                exit /b 1
            )
            python -m venv "%ROOT%.venv"
            if errorlevel 1 exit /b 1
        )
    )
    echo Installing Dust3D Studio dependencies with pip...
    "%ROOT%.venv\Scripts\python.exe" -m pip install --upgrade pip
    if errorlevel 1 exit /b 1
    "%ROOT%.venv\Scripts\python.exe" -m pip install -r "%ROOT%requirements.txt"
    if errorlevel 1 exit /b 1
)

if "%SKIP_DOWNLOAD%"=="0" (
    echo Verifying Sandflow Dust 9B weights and kernel caches...
    "%ROOT%.venv\Scripts\python.exe" "%ROOT%download_model.py"
    if errorlevel 1 exit /b 1
)

echo Setup complete. Run start.bat to launch Dust3D Studio in your browser.
