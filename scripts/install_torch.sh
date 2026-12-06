#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -x "$ROOT/.venv/bin/python" ]]; then echo 'Run ./install.sh first'; exit 1; fi
if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi >/dev/null 2>&1; then
  echo 'No working NVIDIA driver detected; installing CPU-only PyTorch wheels.'
  "$ROOT/.venv/bin/python" -m pip install --upgrade torch torchvision --index-url https://download.pytorch.org/whl/cpu
else
  echo 'NVIDIA driver detected. Consult https://pytorch.org/get-started/locally/ and choose the official wheel matching the displayed driver CUDA compatibility.'
  nvidia-smi
  echo 'This script intentionally does not guess or install a CUDA build. Re-run with the exact official selector command in this virtual environment.'
  exit 2
fi
"$ROOT/.venv/bin/python" - <<'PY'
import torch
print(torch.__version__, torch.cuda.is_available())
if torch.cuda.is_available(): print((torch.ones(1,device='cuda')+1).item())
PY
