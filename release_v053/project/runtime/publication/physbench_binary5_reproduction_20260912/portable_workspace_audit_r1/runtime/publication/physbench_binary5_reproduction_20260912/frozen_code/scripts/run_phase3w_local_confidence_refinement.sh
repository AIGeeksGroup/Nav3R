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
PARENT_WEIGHTS="${PHASE3W_PARENT_WEIGHTS:?Set PHASE3W_PARENT_WEIGHTS to the accepted global-consistency checkpoint}"
AUTHORITATIVE_PARENT_METRICS="${PHASE3W_PARENT_METRICS:?Set PHASE3W_PARENT_METRICS to the accepted global-consistency validation metrics}"
STEPS="${PHASE3W_STEPS:-100}"
INTERVAL="${PHASE3W_CHECKPOINT_INTERVAL:-25}"
VARIANT="${PHASE3W_VARIANT:-phase3w_local_gate_calibrated}"
STATE_ROOT="experiments/recon_phase3_20260721"
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${STEPS}"
LOCK="${STATE_ROOT}/${VARIANT}_seed${SEED}.lock"
STATUS_FILE="${STATE_ROOT}/${VARIANT}_seed${SEED}.status"
PARENT_OUTPUT="${STATE_ROOT}/val_${VARIANT}_parent_seed${SEED}_reliability"
PARENT_METRICS="${PARENT_OUTPUT}/HM3D/metrics.json"
GLOBAL_BASELINE="${PHASE3W_GLOBAL_BASELINE:-${STATE_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json}"
GEOMETRY_SELECTION="reports/${RUN_NAME}_checkpoint_selection.json"
RELIABILITY_SELECTION="reports/${RUN_NAME}_local_confidence_selection.json"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3w seed ${SEED} is already claimed." >&2
  exit 1
fi
cleanup() {
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed pid=%s\n' "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_parent_audit pid=%s seed=%s\n' "$$" "${SEED}" > "${STATUS_FILE}"

for path in "${PARENT_WEIGHTS}" "${AUTHORITATIVE_PARENT_METRICS}" "${GLOBAL_BASELINE}"; do
  if [[ ! -f "${path}" ]]; then
    echo "Missing required Phase3w input: ${path}" >&2
    exit 1
  fi
done

# Re-evaluate the frozen parent once with reliability instrumentation.  The
# Phase3v sweep predates these diagnostics, so its original geometry metrics
# remain authoritative while this paired run supplies confidence/error fields.
if [[ ! -f "${PARENT_METRICS}" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    --data_root data/processed_hm3d \
    --split train \
    --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt \
    --kf_every 1 \
    --max_views 8 \
    --prior_source mvsplat \
    --mvsplat_near 0.5 \
    --mvsplat_far 20.0 \
    --point_outlier_quantile 0.99 \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --local_hint_fusion \
    --local_hint_hidden_dim 64 \
    --no-mvsplat_adaptive_depth \
    --weights "${PARENT_WEIGHTS}" \
    --output_dir "${PARENT_OUTPUT}" \
    --no_save_artifacts
fi

# The refreshed evaluation adds confidence diagnostics, but every pre-existing
# scientific value must remain identical to the accepted parent's authoritative
# metrics. This prevents instrumentation or source updates from silently
# changing geometry before local-gate training begins.
.venv/bin/python - \
  "${AUTHORITATIVE_PARENT_METRICS}" \
  "${PARENT_METRICS}" \
  "${PARENT_WEIGHTS}" <<'PY'
import json
import sys
from pathlib import Path

authoritative_path, refreshed_path, expected_weights = map(Path, sys.argv[1:])
authoritative = json.loads(authoritative_path.read_text(encoding="utf-8"))
refreshed = json.loads(refreshed_path.read_text(encoding="utf-8"))
expected_weights = expected_weights.resolve()
operational = {"runtime_seconds", "peak_gpu_memory_mb"}

def recorded_weights(metrics_path: Path) -> Path:
    config = json.loads(
        metrics_path.with_name("run_config.json").read_text(encoding="utf-8")
    )
    value = config.get("weights")
    if not value:
        raise SystemExit(f"Missing weights provenance: {metrics_path}")
    return Path(value).resolve()

for path in (authoritative_path, refreshed_path):
    actual_weights = recorded_weights(path)
    if actual_weights != expected_weights:
        raise SystemExit(
            f"Parent weights provenance mismatch: {path}: "
            f"{actual_weights} != {expected_weights}"
        )

authoritative_scenes = {item["scene_id"]: item for item in authoritative["scenes"]}
refreshed_scenes = {item["scene_id"]: item for item in refreshed["scenes"]}
if authoritative_scenes.keys() != refreshed_scenes.keys():
    raise SystemExit("Refreshed parent scene set differs from authoritative metrics")

max_difference = 0.0
for key, first in authoritative["mean"].items():
    if key in operational or not isinstance(first, (int, float)):
        continue
    if key not in refreshed["mean"]:
        raise SystemExit(f"Refreshed parent is missing authoritative mean metric: {key}")
    max_difference = max(
        max_difference, abs(float(first) - float(refreshed["mean"][key]))
    )
for scene_id, first_scene in authoritative_scenes.items():
    second_scene = refreshed_scenes[scene_id]
    for key, first in first_scene.items():
        if key in {"scene_id", *operational} or not isinstance(first, (int, float)):
            continue
        if key not in second_scene:
            raise SystemExit(
                f"Refreshed parent is missing {scene_id} authoritative metric: {key}"
            )
        max_difference = max(
            max_difference, abs(float(first) - float(second_scene[key]))
        )
if max_difference > 1e-6:
    raise SystemExit(
        f"Refreshed parent changed scientific metrics: max_abs={max_difference}"
    )
print(json.dumps({"parent_refresh_max_scientific_abs_difference": max_difference}))
PY

export PHASE3_PRETRAINED="${PARENT_WEIGHTS}"
export PHASE3N_SEED="${SEED}"
export PHASE3N_STEPS="${STEPS}"
export PHASE3N_CHECKPOINT_INTERVAL="${INTERVAL}"
export PHASE3N_VARIANT="${VARIANT}"
export PHASE3N_FREEZE_MODE=local_hint_gate
export PHASE3N_REQUIRE_METRIC_ANCHORED=true
export PHASE3N_COVERAGE_WEIGHT=0.10
export PHASE3N_COVERAGE_NORMALIZATION=origin_scale
export PHASE3N_POSE_SCALE_DRIFT_WEIGHT=0.0
export PHASE3N_POSE_GLOBAL_SCALE_WEIGHT=0.50
export PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT=0.10
export PHASE3N_SURFACE_NORMAL_WEIGHT=0.05
export PHASE3N_ANTI_FORGETTING_WEIGHT=0.0
export PHASE3N_LEARNING_RATE="${PHASE3W_LEARNING_RATE:-1e-4}"
export PHASE3_ANTI_FORGETTING_MODE=relative_rms
export PHASE3_CAMERA_LR_MULTIPLIER=1.0
export PHASE3_SCHEDULER_WARMUP_FRACTION="${PHASE3W_WARMUP_FRACTION:-0.10}"
export PHASE3_SCHEDULER_WARMUP_START_LR="${PHASE3W_WARMUP_START_LR:-1e-5}"
export PHASE3_SCHEDULER_ETA_MIN="${PHASE3W_ETA_MIN:-1e-5}"
export PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true
export PHASE3_LOCAL_GATE_CALIBRATION_WEIGHT="${PHASE3W_CALIBRATION_WEIGHT:-0.05}"
export PHASE3_LOCAL_GATE_RELIABILITY_SCALE="${PHASE3W_RELIABILITY_SCALE:-0.10}"

printf 'running_training pid=%s seed=%s steps=%s\n' \
  "$$" "${SEED}" "${STEPS}" > "${STATUS_FILE}"
set +e
bash scripts/run_phase3n_deterministic_checkpoint_pilot.sh
geometry_status=$?
set -e
if [[ "${geometry_status}" -ne 0 && "${geometry_status}" -ne 2 ]]; then
  exit "${geometry_status}"
fi

selection_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --global-baseline "${GLOBAL_BASELINE}"
  --parent "${PARENT_METRICS}"
  --parent-weights "${PARENT_WEIGHTS}"
  --output "${RELIABILITY_SELECTION}"
)
while IFS= read -r metrics; do
  step="$(basename "$(dirname "$(dirname "${metrics}")")" | sed -E 's/.*_step([0-9]+)$/\1/')"
  selection_args+=(--candidate "step${step}=${metrics}")
done < <(find "${STATE_ROOT}" -path "*/val_${RUN_NAME}_step*/HM3D/metrics.json" | sort)

if [[ "${#selection_args[@]}" -le 10 ]]; then
  echo "No Phase3w candidate metrics were produced." >&2
  exit 1
fi

set +e
.venv/bin/python scripts/select_local_confidence_candidate.py "${selection_args[@]}"
reliability_status=$?
set -e
if [[ "${reliability_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${reliability_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${reliability_status}"
fi
printf '%s geometry_status=%s reliability_status=%s geometry_report=%s reliability_report=%s\n' \
  "${FINAL_STATE}" "${geometry_status}" "${reliability_status}" \
  "${GEOMETRY_SELECTION}" "${RELIABILITY_SELECTION}" > "${STATUS_FILE}"
echo "PHASE3W_LOCAL_CONFIDENCE_COMPLETE reliability_status=${reliability_status}"
exit "${reliability_status}"
