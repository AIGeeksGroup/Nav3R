#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
CONDA_ROOT="${CONDA_ROOT:-/home/ubuntu/miniconda3}"
STAGE_ENV="${CORRECTNAV_FIS_RECOVERY_STAGE_ENV:-${CONDA_ROOT}/envs/nav3r-habitat-recovery-source}"
FIXED_ENV="${CORRECTNAV_HABITAT_ENV:-${CONDA_ROOT}/envs/nav3r-habitat}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811"
STATUS="${STATUS_ROOT}/correctnav_fis_environment_recovery_controller.json"
LOG="${STATUS_ROOT}/correctnav_fis_environment_recovery_controller.log"
AUDIT="${STATUS_ROOT}/correctnav_fis_environment_recovery_audit.json"
LOCK_ROOT="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/nav3r-correctnav-fis"
LOCK="${LOCK_ROOT}/environment_recovery.lock"
PREPARATION="${ROOT}/runtime/correctnav/status/correctnav_fis_preparation_manifest.json"
PIPELINE="${ROOT}/scripts/run_correctnav_fis_experiment_pipeline_h800.sh"
EXPECTED_PREPARATION_SHA="af0370622979b2d81d81ab5df12bc6e514e084c11a52f982b7ce569668292f9d"

mkdir -p "${STATUS_ROOT}" "${LOCK_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "environment recovery already running" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  local state="$1" stage="$2" message="$3"
  "${CONDA_ROOT}/bin/python" - "${STATUS}" "${state}" "${stage}" "${message}" \
    "${STAGE_ENV}" "${FIXED_ENV}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path

target = Path(sys.argv[1])
old = json.loads(target.read_text()) if target.is_file() else {}
payload = {
    "schema": "nav3r-correctnav-fis-environment-recovery-controller/v1",
    "status": sys.argv[2],
    "stage": sys.argv[3],
    "message": sys.argv[4],
    "stage_environment": sys.argv[5],
    "fixed_environment": sys.argv[6],
    "gpu_work_launched": False,
    "external_process_interference": False,
    "started_at": old.get("started_at", datetime.now(timezone.utc).isoformat()),
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}

on_error() {
  local rc=$?
  write_status failed "${CURRENT_STAGE:-unknown}" \
    "environment recovery failed with exit code ${rc}; retained stage environment for diagnosis"
  exit "${rc}"
}
trap on_error ERR

actual_preparation_sha="$(sha256sum "${PREPARATION}" | awk '{print $1}')"
[[ "${actual_preparation_sha}" == "${EXPECTED_PREPARATION_SHA}" ]] || {
  echo "preparation manifest SHA mismatch" >&2
  exit 2
}
[[ ! -e "${FIXED_ENV}" ]] || {
  echo "fixed environment already exists; refusing to overwrite" >&2
  exit 3
}

CURRENT_STAGE=conda_base
write_status running "${CURRENT_STAGE}" "creating isolated Python 3.9 and Habitat-Sim 0.3.3 stage environment"
if [[ ! -x "${STAGE_ENV}/bin/python" ]]; then
  "${CONDA_ROOT}/bin/conda" create -y \
    --override-channels -c conda-forge -c aihabitat \
    -p "${STAGE_ENV}" \
    python=3.9.23 'habitat-sim=0.3.3=py3.9_headless*'
fi

STAGE_PYTHON="${STAGE_ENV}/bin/python"
"${STAGE_PYTHON}" -c 'import sys, habitat_sim; assert sys.version_info[:2] == (3, 9); assert habitat_sim.__version__ == "0.3.3"'

CURRENT_STAGE=habitat_lab
write_status running "${CURRENT_STAGE}" "installing pinned local Habitat-Lab and Habitat-Baselines sources"
"${STAGE_PYTHON}" -m pip install --no-input -e \
  "${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab"
"${STAGE_PYTHON}" -m pip install --no-input -e \
  "${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-baselines"

CURRENT_STAGE=correctnav_runtime
write_status running "${CURRENT_STAGE}" "installing pinned public CorrectNav/FIS runtime packages"
"${STAGE_PYTHON}" -m pip install --no-input \
  'torch==2.1.2' 'torchvision==0.16.2' \
  'transformers==4.40.0' 'accelerate==0.29.3' 'peft==0.10.0' \
  'safetensors==0.4.3' 'sentencepiece==0.1.99' 'decord==0.6.0' \
  'einops==0.6.1' 'einops-exts==0.0.4' 'timm==0.9.16' \
  'imageio==2.37.0' 'imageio-ffmpeg==0.6.0' 'av==12.0.0' \
  'opencv-python-headless==4.9.0.80' 'numpy==1.26.4' 'Pillow==10.4.0' \
  'PyYAML==6.0.1' 'requests==2.31.0' 'pytest==8.3.5'

CURRENT_STAGE=stage_verification
write_status running "${CURRENT_STAGE}" "verifying complete stage environment on CPU"
PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES='' "${STAGE_PYTHON}" - <<'PY'
import importlib.metadata as metadata
import sys

expected = {
    "torch": "2.1.2+cu121",
    "torchvision": "0.16.2",
    "transformers": "4.40.0",
    "peft": "0.10.0",
    "accelerate": "0.29.3",
    "av": "12.0.0",
    "imageio": "2.37.0",
    "Pillow": "10.4.0",
    "decord": "0.6.0",
    "habitat-sim": "0.3.3",
    "habitat-lab": "0.3.3",
    "habitat-baselines": "0.3.3",
}
import torch
observed = {name: metadata.version(name) for name in expected}
observed["torch"] = torch.__version__
assert observed == expected, (observed, expected)
assert sys.version_info[:2] == (3, 9)
import habitat
import habitat_sim
import torchvision
import transformers
import peft
import accelerate
import av
import imageio
import PIL
import decord
from habitat_baselines.rl.ddppo.policy import resnet_policy
from CorrectNav.model.language_model.llava_qwen import LlavaQwenForCausalLM
from nav3r.navigation.correctnav_fis_policy import CorrectNavFISPolicy
from nav3r_fis.model.training_wrapper import CorrectNavFISTrainingWrapper
assert torch.cuda.is_initialized() is False
PY

CURRENT_STAGE=fixed_clone
write_status running "${CURRENT_STAGE}" "cloning verified stage environment to the fixed project path"
"${CONDA_ROOT}/bin/conda" create -y --offline --clone "${STAGE_ENV}" -p "${FIXED_ENV}"

CURRENT_STAGE=fixed_audit
write_status running "${CURRENT_STAGE}" "running strict fixed-path CPU environment audit"
PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${PYTHONPATH:-}" \
  CUDA_VISIBLE_DEVICES='' "${FIXED_ENV}/bin/python" \
  "${ROOT}/scripts/audit_correctnav_fis_environment_recovery.py" \
  --expected-python "${FIXED_ENV}/bin/python" \
  --preparation-manifest "${PREPARATION}" \
  --experiment-pipeline "${PIPELINE}" \
  --output "${AUDIT}"

CURRENT_STAGE=complete
write_status complete "${CURRENT_STAGE}" \
  "fixed CorrectNav/FIS environment recovered and strictly audited; GPU pipeline remains stopped"
trap - ERR
