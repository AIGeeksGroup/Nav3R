#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
PYTHON="${PTV3_PYTHON:-${RUNTIME_ROOT}/conda_env/bin/python}"
STATUS_ROOT="${RUNTIME_ROOT}/status"
LOG_ROOT="${RUNTIME_ROOT}/logs"
EXPERIMENT_ROOT="${PTV3_OPT_EXPERIMENT_ROOT:-${RUNTIME_ROOT}/optimized_v3_auxgate_pilot}"
LOCK_DIR="${STATUS_ROOT}/optimized_v3_auxgate_pilot.lock"
PID_FILE="${STATUS_ROOT}/optimized_v3_auxgate_pilot.pid"
RESERVATION="${STATUS_ROOT}/optimized_v3_auxgate_pilot_gpu_reservation.json"
SUMMARY="${STATUS_ROOT}/optimized_v3_auxgate_pilot_summary.json"

MANIFEST="${PTV3_FINAL_MANIFEST:-${RUNTIME_ROOT}/alignment_manifest_17train_5val_final.json}"
TRAIN_ROOT="${PTV3_TRAIN_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
VAL_ROOT="${PTV3_VALIDATION_RECON_ROOT:-${RUNTIME_ROOT}/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train}"
PREFLIGHT="${PTV3_CORRECTED_INTERFACE_PREFLIGHT:-${STATUS_ROOT}/ptv3_corrected_interface_preflight.json}"
MTU3D_ROOT="${PTV3_MTU3D_ROOT:-${RUNTIME_ROOT}/MTU3D-src/MTU3D-main}"
MTU3D_CHECKPOINT="${PTV3_MTU3D_CHECKPOINT:-${PROJECT_ROOT}/Nav-R1/model_archive/extracted_7z/Nav-R1/pytorch_model.bin}"
SONATA_CHECKPOINT="${PTV3_SONATA_CHECKPOINT:-${RUNTIME_ROOT}/checkpoints/sonata.pth}"
TOKENIZER="${PTV3_TOKENIZER:-${RUNTIME_ROOT}/tokenizers/clip-vit-large-patch14}"
IDLE_CONFIRM_SECONDS="${PTV3_IDLE_CONFIRM_SECONDS:-31}"
INITIAL_FUSION_SCALE="${PTV3_OPT_INITIAL_FUSION_SCALE:-0.10}"
RAW_AUX_WEIGHT="${PTV3_OPT_RAW_AUX_WEIGHT:-1.0}"
ADAPTER_LR="${PTV3_OPT_ADAPTER_LR:-3e-4}"
GATE_LR="${PTV3_OPT_GATE_LR:-5e-3}"

mkdir -p "${STATUS_ROOT}" "${LOG_ROOT}" "${EXPERIMENT_ROOT}"
if [[ -s "${SUMMARY}" ]]; then
  echo "optimized_v3_auxgate_pilot_already_complete"
  exit 0
fi
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "optimized_v3_auxgate_pilot_already_running"
  exit 0
fi
trap 'rm -f "${RESERVATION}"; rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
echo "$$" >"${PID_FILE}"

"${PYTHON}" - "${PREFLIGHT}" <<'PY'
import json
import sys

p = json.load(open(sys.argv[1]))
assert p["status"] == "ready"
assert p["train_ready_count"] == 17
assert p["validation_ready_count"] == 5
assert p["training_allowed"] is True
print("optimized_v3_corrected_inputs_verified")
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
    if gpu_idle_once "${gpu}"; then first+=("${gpu}"); fi
  done
  ((${#first[@]} > 0)) || return 1
  sleep "${IDLE_CONFIRM_SECONDS}"
  for gpu in "${first[@]}"; do
    if gpu_idle_once "${gpu}"; then echo "${gpu}"; return 0; fi
  done
  return 1
}

GPU=""
for _ in $(seq 1 720); do
  if GPU="$(select_idle_gpu)"; then break; fi
  sleep 60
done
[[ -n "${GPU}" ]] || { echo "optimized_v3_gpu_idle_timeout"; exit 6; }

"${PYTHON}" - "${RESERVATION}" "${GPU}" "$$" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "gpu": int(sys.argv[2]),
    "launcher_pid": int(sys.argv[3]),
    "purpose": "optimized_v3_raw_fused_auxiliary_pilot",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY

export CUDA_VISIBLE_DEVICES="${GPU}"
export PATH="${RUNTIME_ROOT}/conda_env/bin:${PATH}"
export LD_LIBRARY_PATH="${RUNTIME_ROOT}/conda_env/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${RUNTIME_ROOT}/hf_home"
export TORCH_HOME="${RUNTIME_ROOT}/torch_home"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
cd "${PROJECT_ROOT}"

verify_result() {
  "${PYTHON}" - "$1" "${RAW_AUX_WEIGHT}" <<'PY'
import json
import math
import sys

r = json.load(open(sys.argv[1]))
assert r["status"] == "passed"
assert r["initial_repeat_max_abs_drift"] <= r["loss_selection_margin"]
assert not r["frozen_gradient_seen"]
assert r["navigation_parameters_bitwise_unchanged"]
assert r["sonata_backbone_parameters_bitwise_unchanged"]
assert math.isclose(r["raw_fused_aux_loss_weight"], float(sys.argv[2]))
print("optimized_v3_result_verified", r["seed"], r["steps"], r["best_step"])
PY
}

run_job() {
  local name="$1" steps="$2" eval_every="$3" train_decisions="$4" val_decisions="$5"
  local output="${EXPERIMENT_ROOT}/${name}" result="${EXPERIMENT_ROOT}/${name}/result.json"
  local log="${LOG_ROOT}/optimized_v3_${name}.log"
  if [[ -s "${result}" ]]; then verify_result "${result}"; return 0; fi
  if [[ -d "${output}" ]] && find "${output}" -mindepth 1 -print -quit | grep -q .; then
    echo "optimized_v3_nonempty_output_without_result:${output}"
    return 5
  fi
  "${PYTHON}" scripts/train_ptv3_mtu3d_real_ovon_l40s.py \
    --project-root "${PROJECT_ROOT}" \
    --mtu3d-root "${MTU3D_ROOT}" \
    --checkpoint "${MTU3D_CHECKPOINT}" \
    --sonata-checkpoint "${SONATA_CHECKPOINT}" \
    --tokenizer "${TOKENIZER}" \
    --alignment-manifest "${MANIFEST}" \
    --reconstruction-root "${TRAIN_ROOT}" \
    --validation-reconstruction-root "${VAL_ROOT}" \
    --steps "${steps}" \
    --eval-every "${eval_every}" \
    --train-decisions-per-scene "${train_decisions}" \
    --validation-decisions "${val_decisions}" \
    --seed 42 \
    --point-ablation full \
    --adapter-lr "${ADAPTER_LR}" \
    --gate-lr "${GATE_LR}" \
    --initial-fusion-scale "${INITIAL_FUSION_SCALE}" \
    --raw-fused-aux-loss-weight "${RAW_AUX_WEIGHT}" \
    --evaluation-fusion-scale 0.05 \
    --evaluation-fusion-scale 0.10 \
    --evaluation-fusion-scale 0.20 \
    --evaluation-fusion-scale 0.35 \
    --evaluation-fusion-scale 0.50 \
    --evaluation-fusion-scale 0.75 \
    --evaluation-fusion-scale 0.95 \
    --output-dir "${output}" >"${log}" 2>&1
  verify_result "${result}"
}

# A deterministic end-to-end contract check, followed by a two-epoch pilot over
# 17 x 64 balanced decisions.  Formal multi-seed work is gated on this result.
run_job smoke_seed42 8 4 4 8
run_job pilot_seed42 2176 272 64 64

"${PYTHON}" - "${EXPERIMENT_ROOT}/pilot_seed42/result.json" "${SUMMARY}" <<'PY'
import json
import sys
from pathlib import Path

r = json.load(open(sys.argv[1]))
baseline = r["best_validation"]["aggregate"]["baseline"]
fused = r["best_validation"]["aggregate"]["fused"]
deltas = {
    key: fused[key] - baseline[key]
    for key in ("ground_accuracy", "decision_accuracy", "joint_accuracy")
}
loss_delta = fused["mean_loss"] - baseline["mean_loss"]
promising = (
    max(deltas.values()) >= 0.00625
    or loss_delta <= -0.002
)
payload = {
    "schema": "nav3r-ptv3-optimized-v3-pilot/v1",
    "status": "promising" if promising else "needs_redesign",
    "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
    "baseline": baseline,
    "fused": fused,
    "fused_minus_baseline": {"mean_loss": loss_delta, **deltas},
    "best_step": r["best_step"],
    "fusion_gate_first": r["fusion_gate_first"],
    "fusion_gate_last": r["fusion_gate_last"],
    "raw_fused_aux_loss_weight": r["raw_fused_aux_loss_weight"],
    "formal_multiseed_allowed": promising,
    "sr_spl_claim_allowed": False,
}
Path(sys.argv[2]).write_text(json.dumps(payload, indent=2) + "\n")
print(json.dumps(payload))
PY

echo "optimized_v3_auxgate_pilot_complete"
