#!/usr/bin/env bash
set -euo pipefail

# Single-GPU launcher for the selected H800 host.  Pick one genuinely idle
# physical GPU at launch time and keep all jobs in this experiment on it.
PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${PROJECT_ROOT}/runtime/ptv3}"
STATUS_ROOT="${RUNTIME_ROOT}/status"
PREFLIGHT="${PTV3_CORRECTED_INTERFACE_PREFLIGHT:-${STATUS_ROOT}/ptv3_corrected_interface_preflight.json}"
RESERVATION="${STATUS_ROOT}/expanded_multiscene_gpu_reservation.json"
IDLE_CONFIRM_SECONDS="${PTV3_IDLE_CONFIRM_SECONDS:-31}"

mkdir -p "${STATUS_ROOT}"

"${RUNTIME_ROOT}/conda_env/bin/python" - "${PREFLIGHT}" <<'PY'
import json, sys
p = json.load(open(sys.argv[1]))
assert p["status"] == "ready"
assert p["training_allowed"] is True
assert p["training_started"] is False
assert p["train_ready_count"] == 17
assert p["validation_ready_count"] == 5
print("corrected_interface_preflight_verified")
PY

gpu_idle_once() {
  local gpu="$1" processes memory utilization
  processes="$(nvidia-smi -i "${gpu}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${gpu}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

select_idle_gpu() {
  local -a candidates first_pass
  local gpu
  if [[ -n "${PTV3_GPU_INDEX:-}" ]]; then
    candidates=("${PTV3_GPU_INDEX}")
  else
    candidates=(0 1 2 3 4 5 6 7)
  fi
  while true; do
    first_pass=()
    for gpu in "${candidates[@]}"; do
      if gpu_idle_once "${gpu}"; then
        first_pass+=("${gpu}")
      fi
    done
    if [[ "${#first_pass[@]}" -eq 0 ]]; then
      echo "no_clean_gpu_waiting" >&2
      sleep 60
      continue
    fi
    sleep "${IDLE_CONFIRM_SECONDS}"
    for gpu in "${first_pass[@]}"; do
      if gpu_idle_once "${gpu}"; then
        PHYSICAL_GPU="${gpu}"
        return 0
      fi
    done
    echo "gpu_state_changed_retrying" >&2
  done
}

select_idle_gpu

cleanup() {
  rm -f "${RESERVATION}"
}
trap cleanup EXIT INT TERM

"${RUNTIME_ROOT}/conda_env/bin/python" - "${RESERVATION}" "${PHYSICAL_GPU}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "schema": "nav3r-gpu-reservation/v1",
    "physical_gpu": int(sys.argv[2]),
    "pid": os.getppid(),
    "purpose": "ptv3_corrected_multiscene_experiments",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY

export PROJECT_ROOT RUNTIME_ROOT
export PTV3_GPU_INDEX="${PHYSICAL_GPU}"
export PTV3_IDLE_CONFIRM_SECONDS="${IDLE_CONFIRM_SECONDS}"
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export PTV3_FINAL_MANIFEST="${PTV3_FINAL_MANIFEST:-${RUNTIME_ROOT}/alignment_manifest_17train_5val_final.json}"
export PTV3_PRECOMPUTE_STATUS="${PTV3_PRECOMPUTE_STATUS:-${RUNTIME_ROOT}/status/expanded_scene_precompute_final.json}"
export PTV3_TRAIN_RECON_ROOT="${PTV3_TRAIN_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
export PTV3_VALIDATION_RECON_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train}"
export PTV3_EXPERIMENT_ROOT="${PTV3_EXPERIMENT_ROOT:-${RUNTIME_ROOT}/expanded_17x32_5x64_h800_corrected_v2}"

echo "selected_physical_gpu=${PHYSICAL_GPU}"
bash "${PROJECT_ROOT}/scripts/run_ptv3_multiscene_experiments_l40s.sh"
