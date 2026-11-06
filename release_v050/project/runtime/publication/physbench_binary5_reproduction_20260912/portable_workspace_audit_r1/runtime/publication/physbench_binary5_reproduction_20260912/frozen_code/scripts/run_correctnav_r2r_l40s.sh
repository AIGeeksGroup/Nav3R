#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="${PROJECT_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
PYTHON_BIN="${PYTHON_BIN:-${PROJECT_ROOT}/runtime/conda_envs/nav3r-habitat/bin/python}"
CORRECTNAV_ROOT="${CORRECTNAV_ROOT:-${PROJECT_ROOT}/CorrectNav/source}"
CORRECTNAV_MODEL="${CORRECTNAV_MODEL:-${PROJECT_ROOT}/CorrectNav/deploy/correctnav-checkpoint-1400-localvision}"
HABITAT_LAB_ROOT="${HABITAT_LAB_ROOT:-${PROJECT_ROOT}/runtime/sources/habitat-lab-v0.3.1}"
HABITAT_DATA_ROOT="${HABITAT_DATA_ROOT:-${PROJECT_ROOT}/habitat-data-0.2.5}"
OUTPUT_ROOT="${OUTPUT_ROOT:-${PROJECT_ROOT}/experiments/correctnav_r2r_l40s}"
ZPLUSM_WEIGHTS="${ZPLUSM_WEIGHTS:-${PROJECT_ROOT}/20260723/model/model.safetensors}"
MVSPLAT_CHECKPOINT="${MVSPLAT_CHECKPOINT:-${PROJECT_ROOT}/20260723/dependencies/mvsplat/re10k.ckpt}"
MVSPLAT_CONFIG="${MVSPLAT_CONFIG:-${PROJECT_ROOT}/20260723/dependencies/mvsplat/costvolume_re10k.yaml}"
MAX_EPISODES="${MAX_EPISODES:-0}"
POLICIES="${POLICIES:-official4 single1 single1_zplusm}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
# The host injects a Python 3.12/HPC-X library path that is ABI-incompatible
# with CorrectNav's isolated Python 3.9 PyTorch wheel.
unset LD_LIBRARY_PATH
export PYTHONPATH="${PROJECT_ROOT}:${CORRECTNAV_ROOT}:${PYTHONPATH:-}"
export HF_HOME="${HF_HOME:-${PROJECT_ROOT}/runtime/huggingface}"
export TORCH_HOME="${TORCH_HOME:-${PROJECT_ROOT}/runtime/torch}"

mkdir -p "${OUTPUT_ROOT}" "${HF_HOME}" "${TORCH_HOME}"

common_args=(
  --correctnav-root "${CORRECTNAV_ROOT}"
  --model-path "${CORRECTNAV_MODEL}"
  --data-root "${HABITAT_DATA_ROOT}"
  --habitat-config "${HABITAT_LAB_ROOT}/habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml"
  --max-episodes "${MAX_EPISODES}"
  --device-map auto
)

for policy in ${POLICIES}; do
  output="${OUTPUT_ROOT}/${policy}/val_unseen.jsonl"
  mkdir -p "$(dirname "${output}")"
  extra_args=()
  if [[ "${policy}" == "single1_zplusm" ]]; then
    extra_args=(
      --zplusm-weights "${ZPLUSM_WEIGHTS}"
      --mvsplat-checkpoint "${MVSPLAT_CHECKPOINT}"
      --mvsplat-config "${MVSPLAT_CONFIG}"
      --zplusm-device cuda:0
    )
  fi
  "${PYTHON_BIN}" "${PROJECT_ROOT}/scripts/eval_correctnav_r2r_single_gpu.py" \
    --policy-mode "${policy}" \
    --output-jsonl "${output}" \
    "${common_args[@]}" \
    "${extra_args[@]}"
done
