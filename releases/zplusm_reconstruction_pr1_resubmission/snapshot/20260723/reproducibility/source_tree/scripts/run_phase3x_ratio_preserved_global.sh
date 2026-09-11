#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "${SCRIPT_DIR}")" == "immutable" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "${REPO_ROOT}"

SEED="${1:-42}"
STEPS="${PHASE3X_STEPS:-500}"
INTERVAL="${PHASE3X_CHECKPOINT_INTERVAL:-50}"
VARIANT="${PHASE3X_VARIANT:-phase3x_ratio_preserved_global}"
STATE_ROOT="experiments/recon_phase3_20260721"
LOCK="${STATE_ROOT}/${VARIANT}_seed${SEED}.lock"
STATUS_FILE="${STATE_ROOT}/${VARIANT}_seed${SEED}.status"
SELECTION="reports/phase3_${VARIANT}_seed${SEED}_n${STEPS}_checkpoint_selection.json"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3x seed ${SEED} is already claimed." >&2
  exit 1
fi
cleanup() {
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed pid=%s\n' "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running pid=%s seed=%s steps=%s\n' "$$" "${SEED}" "${STEPS}" > "${STATUS_FILE}"

# Phase3v proved the value of a real warmup/decay schedule but revealed two
# confounds: its absolute scheduler floors collapsed the camera/base LR ratio
# toward 1.0, and L2-SP anchored the newly initialized local gate.  Phase3x
# preserves the 0.30 ratio at every step and leaves local-gate learning to the
# explicitly supervised Phase3w stage.
export PHASE3N_SEED="${SEED}"
export PHASE3N_STEPS="${STEPS}"
export PHASE3N_CHECKPOINT_INTERVAL="${INTERVAL}"
export PHASE3N_VARIANT="${VARIANT}"
export PHASE3N_FREEZE_MODE=hint_camera_depth_no_local
export PHASE3N_REQUIRE_METRIC_ANCHORED=true
export PHASE3N_COVERAGE_WEIGHT=0.10
export PHASE3N_COVERAGE_NORMALIZATION=origin_scale
export PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0
export PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50
export PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10
export PHASE3N_SURFACE_NORMAL_WEIGHT=0.05
export PHASE3N_ANTI_FORGETTING_WEIGHT="${PHASE3X_ANTI_FORGETTING_WEIGHT:-500.0}"
export PHASE3N_LEARNING_RATE="${PHASE3X_LEARNING_RATE:-5e-6}"
export PHASE3_ANTI_FORGETTING_MODE=relative_rms
export PHASE3_ANTI_FORGETTING_SCALE_FLOOR="${PHASE3X_ANTI_FORGETTING_SCALE_FLOOR:-1e-3}"
export PHASE3_CAMERA_LR_MULTIPLIER="${PHASE3X_CAMERA_LR_MULTIPLIER:-0.30}"
export PHASE3_SCHEDULER_WARMUP_FRACTION="${PHASE3X_WARMUP_FRACTION:-0.10}"
export PHASE3_SCHEDULER_WARMUP_START_LR="${PHASE3X_WARMUP_START_LR:-5e-7}"
export PHASE3_SCHEDULER_ETA_MIN="${PHASE3X_ETA_MIN:-5e-7}"
export PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true

.venv/bin/python - <<'PY'
import os

base_lr = float(os.environ["PHASE3N_LEARNING_RATE"])
camera_multiplier = float(os.environ["PHASE3_CAMERA_LR_MULTIPLIER"])
warmup_start_factor = float(os.environ["PHASE3_SCHEDULER_WARMUP_START_LR"]) / base_lr
eta_min_factor = float(os.environ["PHASE3_SCHEDULER_ETA_MIN"]) / base_lr
if not 0.0 < camera_multiplier <= 1.0:
    raise SystemExit("camera multiplier must be in (0, 1]")
if not 0.0 <= warmup_start_factor <= 1.0:
    raise SystemExit("warmup start factor must be in [0, 1]")
if not 0.0 <= eta_min_factor <= 1.0:
    raise SystemExit("eta minimum factor must be in [0, 1]")
print(
    "PHASE3X_PREFLIGHT_OK "
    f"base_lr={base_lr} camera_multiplier={camera_multiplier} "
    f"warmup_start_factor={warmup_start_factor} eta_min_factor={eta_min_factor}"
)
PY

set +e
bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
selection_status=$?
set -e
if [[ "${selection_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${selection_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${selection_status}"
fi
printf '%s selection_status=%s report=%s\n' \
  "${FINAL_STATE}" "${selection_status}" "${SELECTION}" > "${STATUS_FILE}"
echo "PHASE3X_RATIO_PRESERVED_GLOBAL_COMPLETE selection_status=${selection_status}"
exit "${selection_status}"
