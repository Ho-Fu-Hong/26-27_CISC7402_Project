# Activate the project virtual environment and keep every cache inside the project.
# Usage (PowerShell, from the project root):  . .\env.ps1

$ProjectRoot = $PSScriptRoot
$CacheRoot = Join-Path $ProjectRoot ".cache"

$env:PIP_CACHE_DIR = Join-Path $CacheRoot "pip"
$env:TORCH_HOME = Join-Path $CacheRoot "torch"
$env:MPLCONFIGDIR = Join-Path $CacheRoot "matplotlib"
$env:PYTHONPYCACHEPREFIX = Join-Path $CacheRoot "pycache"
$env:PYTHONUTF8 = "1"

$Activate = Join-Path $ProjectRoot ".venv\Scripts\Activate.ps1"
if (Test-Path $Activate) {
    . $Activate
} else {
    Write-Warning ".venv not found; create it with: python -m venv .venv"
}
