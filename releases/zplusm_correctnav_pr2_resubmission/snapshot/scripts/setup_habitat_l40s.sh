#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${PROJECT_ROOT}/runtime}"
CONDA_ROOT="${CONDA_ROOT:-${RUNTIME_ROOT}/miniconda}"
ENV_ROOT="${ENV_ROOT:-${RUNTIME_ROOT}/conda_envs/nav3r-habitat}"
CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${RUNTIME_ROOT}/conda_pkgs}"
HABITAT_LAB_SOURCE="${HABITAT_LAB_SOURCE:-${RUNTIME_ROOT}/sources/habitat-lab-v0.3.1/habitat-lab}"

export CONDA_PKGS_DIRS
mkdir -p \
  "${RUNTIME_ROOT}/downloads" \
  "${RUNTIME_ROOT}/sources" \
  "${CONDA_PKGS_DIRS}"

if [[ ! -x "${CONDA_ROOT}/bin/conda" ]]; then
  installer="${RUNTIME_ROOT}/downloads/miniconda-py310.sh"
  if [[ ! -s "${installer}" ]]; then
    curl -fL --retry 5 \
      https://repo.anaconda.com/miniconda/Miniconda3-py310_24.1.2-0-Linux-x86_64.sh \
      -o "${installer}"
  fi
  bash "${installer}" -b -p "${CONDA_ROOT}"
fi

# The official aihabitat 0.3.3 headless binary is built for CPython 3.9.
# Keeping Habitat in this isolated environment avoids changing Nav3R's
# existing Python 3.12 model/demo environment.
if [[ ! -x "${ENV_ROOT}/bin/python" ]]; then
  "${CONDA_ROOT}/bin/conda" create -y -p "${ENV_ROOT}" \
    python=3.9 \
    "habitat-sim=0.3.3=py3.9_headless*" \
    -c conda-forge \
    -c aihabitat
fi

"${ENV_ROOT}/bin/python" -c \
  "import habitat_sim; print('habitat_sim', habitat_sim.__version__)"

if [[ -d "${HABITAT_LAB_SOURCE}" ]]; then
  "${ENV_ROOT}/bin/python" -m pip install --upgrade pip
  "${ENV_ROOT}/bin/python" -m pip install -e "${HABITAT_LAB_SOURCE}"
  "${ENV_ROOT}/bin/python" -c \
    "import habitat; print('habitat_lab', getattr(habitat, '__version__', '0.3.1-source'))"
else
  printf 'Habitat-Lab source is not ready yet: %s\n' "${HABITAT_LAB_SOURCE}"
fi
