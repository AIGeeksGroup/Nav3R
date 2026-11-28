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
STEPS="${PHASE3V_STEPS:-500}"
INTERVAL="${PHASE3V_CHECKPOINT_INTERVAL:-50}"
VARIANT="${PHASE3V_VARIANT:-phase3v_stable_schedule_relanchor_cam030}"
STATE_ROOT="experiments/recon_phase3_20260721"
LOCK="${STATE_ROOT}/${VARIANT}_seed${SEED}.lock"
STATUS_FILE="${STATE_ROOT}/${VARIANT}_seed${SEED}.status"
SELECTION="reports/phase3_${VARIANT}_seed${SEED}_n${STEPS}_checkpoint_selection.json"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3v seed ${SEED} is already claimed." >&2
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

# Phase3u showed that independently trained camera deltas are not stable across
# seeds.  Phase3v therefore trains hint/depth/camera jointly, but constrains the
# camera head to 30% of the main LR.  A real 10% warmup followed by cosine decay
# replaces the historical full-run warmup, and relative L2-SP anchoring makes
# the anti-forgetting term numerically meaningful across differently scaled
# tensors.  All geometry and metric-scale losses stay fixed from Phase3p/r.
export PHASE3N_SEED="${SEED}"
export PHASE3N_STEPS="${STEPS}"
export PHASE3N_CHECKPOINT_INTERVAL="${INTERVAL}"
export PHASE3N_VARIANT="${VARIANT}"
export PHASE3N_FREEZE_MODE=hint_camera_depth
export PHASE3N_REQUIRE_METRIC_ANCHORED=true
export PHASE3N_COVERAGE_WEIGHT=0.10
export PHASE3N_COVERAGE_NORMALIZATION=origin_scale
export PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0
export PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50
export PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10
export PHASE3N_SURFACE_NORMAL_WEIGHT=0.05
# Historical candidate drift is about 6e-6 in relative-RMS units.  A weight
# of 500 contributes roughly 0.003 at that drift level: large enough to act as
# a guardrail, but still below one percent of the geometry-consistency terms.
export PHASE3N_ANTI_FORGETTING_WEIGHT="${PHASE3V_ANTI_FORGETTING_WEIGHT:-500.0}"
export PHASE3N_LEARNING_RATE="${PHASE3V_LEARNING_RATE:-5e-6}"
export PHASE3_ANTI_FORGETTING_MODE=relative_rms
export PHASE3_ANTI_FORGETTING_SCALE_FLOOR="${PHASE3V_ANTI_FORGETTING_SCALE_FLOOR:-1e-3}"
export PHASE3_CAMERA_LR_MULTIPLIER="${PHASE3V_CAMERA_LR_MULTIPLIER:-0.30}"
export PHASE3_SCHEDULER_WARMUP_FRACTION="${PHASE3V_WARMUP_FRACTION:-0.10}"
export PHASE3_SCHEDULER_WARMUP_START_LR="${PHASE3V_WARMUP_START_LR:-5e-7}"
export PHASE3_SCHEDULER_ETA_MIN="${PHASE3V_ETA_MIN:-5e-7}"

.venv/bin/python - <<'PY'
import os

base_lr = float(os.environ["PHASE3N_LEARNING_RATE"])
camera_lr = base_lr * float(os.environ["PHASE3_CAMERA_LR_MULTIPLIER"])
warmup_start = float(os.environ["PHASE3_SCHEDULER_WARMUP_START_LR"])
eta_min = float(os.environ["PHASE3_SCHEDULER_ETA_MIN"])
warmup_fraction = float(os.environ["PHASE3_SCHEDULER_WARMUP_FRACTION"])
if not 0.0 < warmup_fraction < 1.0:
    raise SystemExit("Phase3v warmup fraction must be in (0, 1)")
if not 0.0 < eta_min <= warmup_start <= camera_lr <= base_lr:
    raise SystemExit(
        "Expected 0 < eta_min <= warmup_start <= camera_lr <= base_lr, got "
        f"{eta_min}, {warmup_start}, {camera_lr}, {base_lr}"
    )
print(
    "PHASE3V_PREFLIGHT_OK "
    f"base_lr={base_lr} camera_lr={camera_lr} "
    f"warmup_fraction={warmup_fraction} eta_min={eta_min}"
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
echo "PHASE3V_STABLE_LONGRUN_COMPLETE selection_status=${selection_status}"
exit "${selection_status}"
