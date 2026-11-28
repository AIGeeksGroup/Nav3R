#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/runtime/conda_envs/nav3r-habitat/bin/python}"
UV_CACHE_DIR="${UV_CACHE_DIR:-${PROJECT_ROOT}/runtime/uv-cache}"

export UV_CACHE_DIR
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/mvsplat:${PYTHONPATH:-}"

if [[ ! -x "${PYTHON_BIN}" ]]; then
  printf 'Python environment does not exist: %s\n' "${PYTHON_BIN}" >&2
  exit 2
fi

# Only the encoder-side dependencies are required. The navigation bridge does
# not render Gaussian splats, so the custom CUDA rasterizer is intentionally
# excluded from this single-GPU inference environment.
uv pip install --python "${PYTHON_BIN}" \
  omegaconf==2.3.0 \
  hydra-core==1.3.2 \
  dacite==1.8.1 \
  jaxtyping==0.2.28 \
  beartype==0.18.5 \
  e3nn==0.5.1 \
  wandb==0.17.0 \
  colorspacious==1.1.2 \
  scikit-image==0.22.0 \
  timm==0.9.16 \
  roma \
  huggingface-hub==0.22.2 \
  pytorch-lightning==2.2.4 \
  plyfile \
  tabulate

env -u LD_LIBRARY_PATH "${PYTHON_BIN}" - <<'PY'
from nav3r.bridge.mvsplat_bridge import MVSplatPriorBridge
from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider
from nav3r.visualization.utils import get_mvsplat_bridge, get_stream3r_model

print("zplusm_import", ZPlusMGeometryProvider.__name__)
print("mvsplat_import", MVSplatPriorBridge.__name__)
print("bridge_factory", get_mvsplat_bridge.__name__)
print("stream3r_factory", get_stream3r_model.__name__)
PY
