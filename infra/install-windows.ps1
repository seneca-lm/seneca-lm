# SENECA One-Line Auto-Detect Installer for Windows 10/11
# Usage (PowerShell):
#   irm https://raw.githubusercontent.com/seneca-lm/seneca-lm/main/infra/install-windows.ps1 | iex

$ErrorActionPreference = "Stop"

Write-Host "`n=== SENECA Node Installer (Windows · Auto-Detect) ===" -ForegroundColor Cyan

# 1. Ensure uv is installed for fast, isolated Python 3.12 environments
if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "[1/3] Installing uv..." -ForegroundColor Yellow
    irm https://astral.sh/uv/install.ps1 | iex
    $env:Path = "$env:USERPROFILE\.local\bin;$env:Path"
}

$InstallDir = "$env:USERPROFILE\.seneca\app"
New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

Write-Host "[2/3] Creating isolated Python 3.12 environment..." -ForegroundColor Yellow
uv venv "$InstallDir\.venv" --python 3.12
$PyBin = "$InstallDir\.venv\Scripts\python.exe"

# 2. Auto-detect GPU (NVIDIA CUDA -> cu124; fallback -> CPU)
$HasNvidia = $null -ne (Get-Command nvidia-smi -ErrorAction SilentlyContinue)
if ($HasNvidia) {
    Write-Host "[3/3] Detected NVIDIA GPU — installing PyTorch CUDA 12.4 (bf16/fp16/fp32) + seneca-node..." -ForegroundColor Green
    uv pip install --python $PyBin torch --index-url https://download.pytorch.org/whl/cu124
} else {
    Write-Host "[3/3] No NVIDIA CUDA driver detected — installing PyTorch CPU (fp32) + seneca-node..." -ForegroundColor Yellow
    Write-Host "      (Tip: for AMD GPUs, run inside Linux/WSL2 with ROCm for bf16 acceleration.)" -ForegroundColor DarkGray
    uv pip install --python $PyBin torch --index-url https://download.pytorch.org/whl/cpu
}

uv pip install --python $PyBin "git+https://github.com/seneca-lm/seneca-lm.git"

Write-Host "`nInstalled! Run benchmark & join:" -ForegroundColor Cyan
Write-Host "  $InstallDir\.venv\Scripts\seneca-node.exe benchmark" -ForegroundColor White
Write-Host "  $InstallDir\.venv\Scripts\seneca-node.exe join --anon --idle-only`n" -ForegroundColor White
