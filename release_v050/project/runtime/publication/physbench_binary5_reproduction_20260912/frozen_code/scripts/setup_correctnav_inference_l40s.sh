#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/runtime/conda_envs/nav3r-habitat/bin/python}"
CORRECTNAV_ROOT="${CORRECTNAV_ROOT:-${PROJECT_ROOT}/CorrectNav/source}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECT_ROOT}/runtime/uv-cache}"

export UV_CACHE_DIR
mkdir -p "${UV_CACHE_DIR}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'Python environment does not exist: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi

# CorrectNav's published inference stack uses PyTorch 2.1.2/CUDA 12.1.
# The L40S driver is backward compatible with this runtime.
uv pip install --python "${PYTHON_BIN}" \
  --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.1.2 \
  torchvision==0.16.2

# FlashAttention is deliberately omitted: the single-GPU evaluator selects
# PyTorch SDPA, which avoids a fragile local CUDA compilation.
uv pip install --python "${PYTHON_BIN}" \
  numpy==1.26.4 \
  transformers==4.40.0 \
  accelerate==0.29.3 \
  safetensors \
  sentencepiece \
  shortuuid \
  "httpx==0.24.0" \
  einops \
  ftfy \
  timm \
  av \
  decord \
  tyro \
  fastdtw \
  filelock \
  pillow==10.4.0 \
  opencv-python-headless

uv pip install --python "${PYTHON_BIN}" --no-deps -e "${CORRECTNAV_ROOT}"

env -u LD_LIBRARY_PATH "${PYTHON_BIN}" - <<'PY'
import torch
import transformers
from CorrectNav.model.builder import load_pretrained_model

print("torch", torch.__version__)
print("transformers", transformers.__version__)
print("correctnav_import", load_pretrained_model.__name__)
PY
