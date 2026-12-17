$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    throw "Virtual environment not found at $Root\.venv. Run .\setup.ps1 or .\setup.bat first."
}

$env:HF_HOME = Join-Path $Root ".hf-cache"
$env:PYTHONUNBUFFERED = "1"
$env:PYTORCH_CUDA_ALLOC_CONF = "max_split_size_mb:512"

if (-not $env:DUST_MODEL_PATH) {
    $SingleWeights = Join-Path $Root "models\dust-research-v1-9b\model.safetensors"
    $IndexWeights = Join-Path $Root "models\dust-research-v1-9b\model.safetensors.index.json"
    if ((-not (Test-Path $SingleWeights)) -and (-not (Test-Path $IndexWeights))) {
        & $VenvPy (Join-Path $Root "download_model.py")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

& $VenvPy (Join-Path $Root "app.py") --inbrowser @args
exit $LASTEXITCODE
