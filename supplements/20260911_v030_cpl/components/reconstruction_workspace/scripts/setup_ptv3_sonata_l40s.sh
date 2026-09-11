#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PTV3_RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
ENV_ROOT="${PTV3_ENV_ROOT:-${RUNTIME_ROOT}/conda_env}"
CONDA="${CONDA_EXE:-${PROJECT_ROOT}/runtime/miniconda/bin/conda}"
SONATA_ROOT="${SONATA_ROOT:-${RUNTIME_ROOT}/sonata}"

mkdir -p "${RUNTIME_ROOT}" "${PROJECT_ROOT}/runtime/logs"

if [[ ! -x "${ENV_ROOT}/bin/python" ]]; then
  "${CONDA}" create -p "${ENV_ROOT}" python=3.10 pip -y
fi

# PyTorch 2.5's conda build expects the pre-MKL-2025 iJIT symbols.  Pin both
# packages explicitly before importing torch; otherwise libtorch_cpu.so fails
# before CUDA is reached.
"${CONDA}" install -p "${ENV_ROOT}" -y mkl=2023.1.0 intel-openmp=2023.1.0

if ! "${ENV_ROOT}/bin/python" -c \
  'import torch, torchvision; assert torch.__version__.startswith("2.5.0")' \
  >/dev/null 2>&1; then
  "${CONDA}" install -p "${ENV_ROOT}" -y \
    pytorch=2.5.0 torchvision=0.20.0 pytorch-cuda=12.4 \
    -c pytorch -c nvidia
fi
if ! "${ENV_ROOT}/bin/python" -m pip --version >/dev/null 2>&1; then
  "${CONDA}" install -p "${ENV_ROOT}" -y --force-reinstall \
    pip=25.1 setuptools=80.10.2 wheel
else
  "${CONDA}" install -p "${ENV_ROOT}" -y setuptools=80.10.2 wheel
fi
"${ENV_ROOT}/bin/python" -m pip install \
  'numpy<=1.26.4' scipy addict timm psutil huggingface_hub ninja \
  'transformers==4.37.2' 'hydra-core==1.3.2' 'omegaconf==2.3.0' \
  'einops==0.6.0' fvcore
"${ENV_ROOT}/bin/python" -m pip install \
  torch-scatter -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
"${ENV_ROOT}/bin/python" -m pip install spconv-cu124

PYTHONPATH="${SONATA_ROOT}:${PYTHONPATH:-}" "${ENV_ROOT}/bin/python" - <<'PY'
import torch
import spconv.pytorch
import torch_scatter
import sonata

print({
    "torch": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_available": torch.cuda.is_available(),
    "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    "spconv": spconv.__version__,
    "torch_scatter": torch_scatter.__version__,
    "sonata_import": sonata is not None,
})
PY
