#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
STATUS_ROOT="${RUNTIME_ROOT}/status"
LOG_ROOT="${RUNTIME_ROOT}/logs"
OUTPUT_ROOT="${RUNTIME_ROOT}/corrected_v2_gate_sweep_seed42"
RESULT="${OUTPUT_ROOT}/result.json"
LOCK_DIR="${STATUS_ROOT}/corrected_v2_gate_sweep.lock"
PID_FILE="${STATUS_ROOT}/corrected_v2_gate_sweep.pid"
RESERVATION="${STATUS_ROOT}/corrected_v2_gate_sweep_gpu_reservation.json"
LOG="${LOG_ROOT}/corrected_v2_gate_sweep_seed42.log"

MANIFEST="${PTV3_FINAL_MANIFEST:-${RUNTIME_ROOT}/alignment_manifest_17train_5val_final.json}"
TRAIN_ROOT="${PTV3_TRAIN_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
VAL_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train}"
PREFLIGHT="${PTV3_CORRECTED_INTERFACE_PREFLIGHT:-${STATUS_ROOT}/ptv3_corrected_interface_preflight.json}"
ADAPTER="${PTV3_GATE_SWEEP_ADAPTER:-${RUNTIME_ROOT}/expanded_17x32_5x64_h800_corrected_v2/full_seed42/best_adapter.pt}"
MTU3D_ROOT="${PTV3_MTU3D_ROOT:-${RUNTIME_ROOT}/MTU3D-src/MTU3D-main}"
MTU3D_CHECKPOINT="${PTV3_MTU3D_CHECKPOINT:-${PROJECT_ROOT}/Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin}"
SONATA_CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-${RUNTIME_ROOT}/checkpoints/sonata.pth}"
TOKENIZER="${PTV3_TOKENIZER:-${RUNTIME_ROOT}/tokenizers/clip-vit-large-patch14}"
IDLE_CONFIRM_SECONDS="${PTV3_IDLE_CONFIRM_SECONDS:-31}"

mkdir -p "${STATUS_ROOT}" "${LOG_ROOT}"
if [[ -s "${RESULT}" ]]; then
  echo "corrected_gate_sweep_already_complete"
  exit 0
fi
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "corrected_gate_sweep_already_running"
  exit 0
fi
trap 'rm -f "${RESERVATION}"; rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
echo "$$" >"${PID_FILE}"

"${PYTHON}" - "${PREFLIGHT}" "${ADAPTER}" <<'PY'
import json
import sys
from pathlib import Path

preflight = json.loads(Path(sys.argv[1]).read_text())
assert preflight["status"] == "ready"
assert preflight["train_ready_count"] == 17
assert preflight["validation_ready_count"] == 5
assert preflight["training_allowed"] is True
assert Path(sys.argv[2]).is_file()
print("corrected_gate_sweep_inputs_verified")
PY

gpu_idle_once() {
  local gpu="$1" processes memory utilization
  processes="$(nvidia-smi -i "${gpu}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${gpu}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${gpu}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

select_idle_gpu() {
  local first=() gpu
  for gpu in $(seq 0 7); do
    if gpu_idle_once "${gpu}"; then
      first+=("${gpu}")
    fi
  done
  ((${#first[@]} > 0)) || return 1
  sleep "${IDLE_CONFIRM_SECONDS}"
  for gpu in "${first[@]}"; do
    if gpu_idle_once "${gpu}"; then
      echo "${gpu}"
      return 0
    fi
  done
  return 1
}

GPU=""
for _ in $(seq 1 720); do
  if GPU="$(select_idle_gpu)"; then
    break
  fi
  sleep 60
done
[[ -n "${GPU}" ]] || { echo "corrected_gate_sweep_gpu_idle_timeout"; exit 6; }

"${PYTHON}" - "${RESERVATION}" "${GPU}" "$$" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "gpu": int(sys.argv[2]),
    "launcher_pid": int(sys.argv[3]),
    "purpose": "corrected_v2_adapter_fusion_scale_sweep",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY

mkdir -p "${OUTPUT_ROOT}"
cd "${PROJECT_ROOT}"
export CUDA_VISIBLE_DEVICES="${GPU}"
export PATH="${RUNTIME_ROOT}/conda_env/bin:${PATH}"
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/conda_env/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${RUNTIME_ROOT}/hf_home"
export TORCH_HOME="${RUNTIME_ROOT}/torch_home"
export CUBLAS_WORKSPACE_CONFIG=:4096:8

"${PYTHON}" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
  --project-root "${PROJECT_ROOT}" \
  --mtu3d-root "${MTU3D_ROOT}" \
  --checkpoint "${MTU3D_CHECKPOINT}" \
  --sonata-checkpoint "${SONATA_CHECKPOINT}" \
  --tokenizer "${TOKENIZER}" \
  --alignment-manifest "${MANIFEST}" \
  --reconstruction-root "${TRAIN_ROOT}" \
  --validation-reconstruction-root "${VAL_ROOT}" \
  --steps 0 \
  --eval-every 1 \
  --train-decisions-per-scene 32 \
  --validation-decisions 64 \
  --seed 42 \
  --point-ablation full \
  --load-adapter "${ADAPTER}" \
  --evaluation-fusion-scale 0.01 \
  --evaluation-fusion-scale 0.025 \
  --evaluation-fusion-scale 0.05 \
  --evaluation-fusion-scale 0.10 \
  --evaluation-fusion-scale 0.20 \
  --evaluation-fusion-scale 0.35 \
  --evaluation-fusion-scale 0.50 \
  --evaluation-fusion-scale 0.75 \
  --evaluation-fusion-scale 0.95 \
  --output-dir "${OUTPUT_ROOT}" >"${LOG}" 2>&1

"${PYTHON}" - "${RESULT}" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1]))
assert result["status"] == "passed"
assert result["initial_repeat_max_abs_drift"] <= result["loss_selection_margin"]
assert not result["frozen_gradient_seen"]
assert result["navigation_parameters_bitwise_unchanged"]
assert result["sonata_backbone_parameters_bitwise_unchanged"]
assert len(result["fusion_scale_sweep"]) == 9
print("corrected_gate_sweep_complete")
PY
