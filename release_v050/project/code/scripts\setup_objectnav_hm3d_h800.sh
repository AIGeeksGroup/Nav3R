#!/usr/bin/env bash
set -euo pipefail

# Environments stay on node-local NVMe.  HM3D, checkpoints and experiment
# outputs remain at the remote project root and are never copied to a client.
PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
LOCAL_ROOT="${OBJECTNAV_LOCAL_ROOT:-/mnt/nvme/home/conda_envs/Nav3R_ObjectNav}"
CONDA="${CONDA_EXE:-/home/ubuntu/miniconda3/bin/conda}"
MAIN_ENV="${OBJECTNAV_MAIN_ENV:-${LOCAL_ROOT}/envs/habitat-correctnav}"
PTV3_ENV="${OBJECTNAV_PTV3_ENV:-${LOCAL_ROOT}/envs/ptv3}"
STATUS_ROOT="${PROJECT_ROOT}/runtime/objectnav_hm3d_v2/status"
PYPI_INDEX_URL="${PYPI_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple}"
SONATA_SOURCE_COMMIT="18c09ff8d713494f78a8213792262b910977a65d"
SONATA_SOURCE_ROOT="${OBJECTNAV_SONATA_ROOT:-${LOCAL_ROOT}/sources/sonata_codeload}"

mkdir -p \
  "${LOCAL_ROOT}/envs" "${LOCAL_ROOT}/pkgs_main" \
  "${LOCAL_ROOT}/pkgs_ptv3" "${LOCAL_ROOT}/tmp" \
  "${LOCAL_ROOT}/logs" "${LOCAL_ROOT}/pycache" "${STATUS_ROOT}"
export TMPDIR="${LOCAL_ROOT}/tmp"
export PIP_CACHE_DIR="${LOCAL_ROOT}/pip_cache"
export PIP_CONFIG_FILE=/dev/null
export PYTHONPYCACHEPREFIX="${LOCAL_ROOT}/pycache"

# The shared Ceph copy can stall on individual source pages.  Keep an exact
# official source snapshot on the same remote node; weights stay on Ceph.
if [[ ! -f "${SONATA_SOURCE_ROOT}/sonata/__init__.py" ]]; then
  SONATA_ARCHIVE="${LOCAL_ROOT}/downloads/sonata-${SONATA_SOURCE_COMMIT}.tar.gz"
  mkdir -p "${LOCAL_ROOT}/downloads" "${SONATA_SOURCE_ROOT}"
  curl -L --fail --retry 3 \
    -o "${SONATA_ARCHIVE}" \
    "https://codeload.github.com/facebookresearch/sonata/tar.gz/${SONATA_SOURCE_COMMIT}"
  tar -xzf "${SONATA_ARCHIVE}" -C "${SONATA_SOURCE_ROOT}" \
    --strip-components=1
fi

if [[ ! -x "${MAIN_ENV}/bin/python" ]]; then
  CONDA_PKGS_DIRS="${LOCAL_ROOT}/pkgs_main" \
    "${CONDA}" create -y --override-channels \
      -c conda-forge -c aihabitat -p "${MAIN_ENV}" \
      python=3.9.23 'habitat-sim=0.3.3=py3.9_headless*'
fi
"${MAIN_ENV}/bin/python" -m pip install --no-input --index-url "${PYPI_INDEX_URL}" \
  'torch==2.1.2' 'torchvision==0.16.2' \
  'transformers==4.40.0' 'accelerate==0.29.3' 'peft==0.10.0' \
  'safetensors==0.4.3' 'sentencepiece==0.1.99' 'decord==0.6.0' \
  'einops==0.6.1' 'einops-exts==0.0.4' 'timm==0.9.16' \
  'imageio==2.37.0' 'imageio-ffmpeg==0.6.0' 'av==12.0.0' \
  'opencv-python-headless==4.9.0.80' 'numpy==1.26.4' 'Pillow==10.4.0' \
  'PyYAML==6.0.1' 'requests==2.31.0' 'pytest==8.3.5' 'scipy==1.13.1'

if [[ ! -x "${PTV3_ENV}/bin/python" ]]; then
  CONDA_PKGS_DIRS="${LOCAL_ROOT}/pkgs_ptv3" \
    "${CONDA}" create -y -p "${PTV3_ENV}" \
      python=3.10 pip mkl=2023.1.0 intel-openmp=2023.1.0 \
      pytorch=2.5.0 torchvision=0.20.0 pytorch-cuda=12.4 \
      -c pytorch -c nvidia -c defaults
fi
"${PTV3_ENV}/bin/python" -m pip install --no-input --index-url "${PYPI_INDEX_URL}" \
  'numpy<=1.26.4' scipy addict timm psutil huggingface_hub ninja \
  'transformers==4.37.2' 'hydra-core==1.3.2' 'omegaconf==2.3.0' \
  'einops==0.6.0' fvcore
"${PTV3_ENV}/bin/python" -m pip install --no-input \
  torch-scatter -f https://data.pyg.org/whl/torch-2.5.0+cu124.html
"${PTV3_ENV}/bin/python" -m pip install --no-input \
  --index-url "${PYPI_INDEX_URL}" spconv-cu124

export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/third_party/CorrectNav:${PYTHONPATH:-}"
CUDA_VISIBLE_DEVICES=0 "${MAIN_ENV}/bin/python" - <<'PY'
import habitat_sim, torch, transformers
from CorrectNav.model.language_model.llava_qwen import LlavaQwenForCausalLM
assert habitat_sim.__version__ == "0.3.3"
assert torch.cuda.is_available()
print(torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))
PY

PYTHONPATH="${SONATA_SOURCE_ROOT}:${PROJECT_ROOT}:${PYTHONPATH:-}" \
CUDA_VISIBLE_DEVICES=0 "${PTV3_ENV}/bin/python" - <<'PY'
import sonata, spconv.pytorch, torch, torch_scatter
assert torch.cuda.is_available()
print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))
PY

"${MAIN_ENV}/bin/python" - "${STATUS_ROOT}/environment.json" \
  "${MAIN_ENV}" "${PTV3_ENV}" <<'PY'
import importlib.metadata as md
import json, sys
from datetime import datetime, timezone
from pathlib import Path
target, main_env, ptv3_env = map(Path, sys.argv[1:])
payload = {
    "schema": "nav3r-hm3d-objectnav-environment/v1",
    "status": "complete",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "main_environment": str(main_env),
    "ptv3_environment": str(ptv3_env),
    "sonata_source_commit": "18c09ff8d713494f78a8213792262b910977a65d",
    "main_versions": {
        name: md.version(name)
        for name in ("habitat-sim", "torch", "transformers", "imageio")
    },
    "data_and_models_copied_to_client": False,
}
target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
PY
