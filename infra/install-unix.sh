#!/usr/bin/env bash
# SENECA One-Line Auto-Detect Installer for Linux (NVIDIA CUDA / AMD ROCm / CPU) & macOS (Apple Silicon MPS)
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/seneca-lm/seneca-lm/main/infra/install-unix.sh | bash
set -euo pipefail

echo ""
echo "=== SENECA Node Installer (Auto-Detect) ==="

OS_NAME="$(uname -s)"
ARCH_NAME="$(uname -m)"
INSTALL_DIR="${HOME}/.seneca/app"
mkdir -p "${INSTALL_DIR}"

# 1. Ensure uv is installed for fast, isolated Python 3.12 environments
if ! command -v uv >/dev/null 2>&1; then
  echo "[1/3] Installing uv..."
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="${HOME}/.local/bin:${HOME}/.cargo/bin:${PATH}"
fi

echo "[2/3] Creating isolated Python 3.12 environment at ${INSTALL_DIR}/.venv..."
uv venv "${INSTALL_DIR}/.venv" --python 3.12
PY_BIN="${INSTALL_DIR}/.venv/bin/python"

# 2. Hardware auto-detection
if [[ "${OS_NAME}" == "Darwin" ]]; then
  echo "[3/3] Detected macOS (${ARCH_NAME}) — installing PyTorch (Apple Silicon MPS · fp32) + seneca-node..."
  uv pip install --python "${PY_BIN}" torch
elif command -v nvidia-smi >/dev/null 2>&1; then
  echo "[3/3] Detected NVIDIA GPU (CUDA) — installing PyTorch CUDA 12.4 (bf16/fp16/fp32) + seneca-node..."
  uv pip install --python "${PY_BIN}" torch --index-url https://download.pytorch.org/whl/cu124
elif command -v rocminfo >/dev/null 2>&1 || [[ -e /dev/kfd ]]; then
  echo "[3/3] Detected AMD GPU (ROCm) — installing PyTorch ROCm 6.2 (bf16) + seneca-node..."
  uv pip install --python "${PY_BIN}" torch --index-url https://download.pytorch.org/whl/rocm6.2
else
  echo "[3/3] No supported GPU detected — installing PyTorch CPU (fp32) + seneca-node..."
  uv pip install --python "${PY_BIN}" torch --index-url https://download.pytorch.org/whl/cpu
fi

uv pip install --python "${PY_BIN}" "git+https://github.com/seneca-lm/seneca-lm.git"

# Symlink seneca-node into ~/.local/bin for direct CLI usage
mkdir -p "${HOME}/.local/bin"
ln -sf "${INSTALL_DIR}/.venv/bin/seneca-node" "${HOME}/.local/bin/seneca-node"

echo ""
echo "Installed seneca-node -> ${HOME}/.local/bin/seneca-node"
echo "Run benchmark & join:"
echo "  seneca-node benchmark"
echo "  seneca-node join --anon --idle-only"
echo ""
