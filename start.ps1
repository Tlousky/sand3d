$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"

if (-not (Test-Path $VenvPy)) {
    Write-Error "Virtual environment not found at $Root\.venv. Run .\setup.ps1 or .\setup.bat first."
    exit 1
}

if (-not $env:HF_HOME) { $env:HF_HOME = Join-Path $Root ".hf-cache" }
$env:PYTHONUNBUFFERED = "1"
if (-not $env:PYTORCH_CUDA_ALLOC_CONF) { $env:PYTORCH_CUDA_ALLOC_CONF = "garbage_collection_threshold:0.8" }

if (-not $env:DUST_MODEL_PATH) {
    $SingleWeights = Join-Path $Root "models\dust-research-v1-9b\model.safetensors"
    $IndexWeights = Join-Path $Root "models\dust-research-v1-9b\model.safetensors.index.json"
    if ((-not (Test-Path $SingleWeights)) -and (-not (Test-Path $IndexWeights))) {
        & $VenvPy (Join-Path $Root "download_model.py")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

$OpenBrowser = $true
$ForwardArgs = @()
foreach ($a in $args) {
    if ($a -eq "--no-browser") {
        $OpenBrowser = $false
    } else {
        $ForwardArgs += $a
    }
}

if ($OpenBrowser) {
    & $VenvPy (Join-Path $Root "app.py") --inbrowser @ForwardArgs
} else {
    & $VenvPy (Join-Path $Root "app.py") @ForwardArgs
}
exit $LASTEXITCODE
