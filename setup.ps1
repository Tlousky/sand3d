param(
    [switch]$SkipDownload,
    [switch]$ForceDownload
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$env:UV_CACHE_DIR = Join-Path $Root ".uv-cache"
$env:HF_HOME = Join-Path $Root ".hf-cache"
$VenvPy = Join-Path $Root ".venv\Scripts\python.exe"
$ReqFile = Join-Path $Root "requirements.txt"

if (Get-Command uv -ErrorAction SilentlyContinue) {
    if (-not (Test-Path $VenvPy)) {
        Write-Host "Creating Python 3.13 virtual environment with uv..."
        & uv venv --python 3.13 (Join-Path $Root ".venv")
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    Write-Host "Installing Dust3D Studio dependencies..."
    & uv pip install --python $VenvPy -r $ReqFile
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
} else {
    if (-not (Test-Path $VenvPy)) {
        if (Get-Command py -ErrorAction SilentlyContinue) {
            Write-Host "Creating Python 3.13 virtual environment with py -3.13..."
            & py -3.13 -m venv (Join-Path $Root ".venv")
            if ($LASTEXITCODE -ne 0) {
                throw "Python 3.13 is required for bpy 5.2.5. Install uv or Python 3.13 and re-run setup.ps1."
            }
        } else {
            throw "Neither uv nor py launcher found. Install uv (https://docs.astral.sh/uv/) or Python 3.13."
        }
    }
    & $VenvPy -m pip install --upgrade pip
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $VenvPy -m pip install -r $ReqFile
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

if (-not $SkipDownload) {
    $dlArgs = @(Join-Path $Root "download_model.py")
    if ($ForceDownload) { $dlArgs += "--force" }
    Write-Host "Verifying Sandflow Dust 9B weights and kernel caches..."
    & $VenvPy @dlArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}

Write-Host "Setup complete. Run .\start.bat or .\start.ps1 to launch Dust3D Studio in your browser."
