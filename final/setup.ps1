# One-time setup on a new Windows laptop: uv + Python 3.13 venv + packages + self-test.
# Run with final\setup.bat (double-click), or:
#   powershell -ExecutionPolicy Bypass -File final\setup.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
Write-Host "== BCI car setup in $(Get-Location) ==" -ForegroundColor Cyan

# 1. uv
$uv = Get-Command uv -ErrorAction SilentlyContinue
if (-not $uv) {
    Write-Host "[1/4] Installing uv ..."
    try {
        powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
        $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
    } catch {
        Write-Host "  official installer failed, trying pip ..."
        python -m pip install --user uv
    }
}
function Invoke-Uv { if (Get-Command uv -ErrorAction SilentlyContinue) { uv @args } else { python -m uv @args } }
Write-Host "[1/4] uv: $(Invoke-Uv --version)"

# Antivirus / school networks may intercept HTTPS: use the Windows certificate store
$env:UV_SYSTEM_CERTS = "1"

# 2. venv (Python 3.13 is downloaded by uv if missing)
if (-not (Test-Path .venv\Scripts\python.exe)) {
    Write-Host "[2/4] Creating .venv (Python 3.13) ..."
    Invoke-Uv venv .venv --python 3.13
} else { Write-Host "[2/4] .venv already exists" }

# 3. packages
Write-Host "[3/4] Installing packages ..."
Invoke-Uv pip install --python .venv\Scripts\python.exe -r final\requirements-final.txt

# 4. self-test
Write-Host "[4/4] Self-test ..."
.venv\Scripts\python.exe -c "import numpy, scipy, pylsl, pygame, serial; from final.ssvep import SSVEPClassifier; print('OK: numpy', numpy.__version__, '| pylsl', pylsl.__version__, '| pygame', pygame.version.ver)"
Write-Host ""
Write-Host "Setup done. Next: double-click final\run_mock.bat to see the car screen." -ForegroundColor Green
