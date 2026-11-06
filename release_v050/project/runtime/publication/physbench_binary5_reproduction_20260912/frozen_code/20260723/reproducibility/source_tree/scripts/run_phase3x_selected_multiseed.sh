#!/usr/bin/env bash
set -euo pipefail

# Reproduce the checkpoint selected by the seed-42 Phase3x sweep with two
# independent training seeds.  This runner deliberately keeps the local
# confidence gate frozen: Phase3x is the global geometry parent for Phase3w,
# where local confidence learning is isolated and evaluated separately.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../.project-root" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -f "${SCRIPT_DIR}/../../.project-root" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  echo "Cannot locate Nav3R repository root from ${SCRIPT_DIR}" >&2
  exit 1
fi
cd "${REPO_ROOT}"
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

EVAL_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
BASELINE="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
SELECTION="reports/phase3_phase3x_ratio_preserved_global_seed42_n500_checkpoint_selection.json"
CORE_MANIFEST="reports/provenance/20260722_phase3x_core.sha256"
LOCK="${EVAL_ROOT}/phase3x_selected_multiseed.lock"
STATUS_FILE="${EVAL_ROOT}/phase3x_selected_multiseed.status"
INPUT_PROVENANCE="reports/provenance/phase3x_selected_multiseed_inputs.sha256"
VARIANT="phase3x_ratio_preserved_global"
STEPS=500
CHECKPOINT_INTERVAL=50
REPLICATION_SEEDS=(123 777)
FINAL_STATE="failed"

mkdir -p "${EVAL_ROOT}" "$(dirname "${INPUT_PROVENANCE}")"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3x selected multiseed replication is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${BASELINE}" "${SELECTION}" "${CORE_MANIFEST}" \
  "scripts/summarize_phase3_multiseed.py"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required Phase3x artifact: ${required}" >&2
    exit 1
  fi
done

# Refuse to replicate a seed-42 result with a different implementation.
sha256sum --check --strict "${CORE_MANIFEST}"
sha256sum "${CORE_MANIFEST}" "${SELECTION}" "${BASELINE}" \
  "${BASH_SOURCE[0]}" "scripts/summarize_phase3_multiseed.py" \
  > "${INPUT_PROVENANCE}"

selected_step="$(.venv/bin/python - "${SELECTION}" <<'PY'
import json
import sys

payload = json.load(open(sys.argv[1], encoding="utf-8"))
selected = payload.get("selected")
if not isinstance(selected, str) or not selected.startswith("step"):
    raise SystemExit("Phase3x seed-42 selection has no accepted step")
record = next(
    (item for item in payload.get("candidates", []) if item.get("name") == selected),
    None,
)
if record is None or not record.get("eligible"):
    raise SystemExit("Phase3x selected record is missing or ineligible")
policy = payload.get("policy", {})
if not policy.get("require_metric_anchored"):
    raise SystemExit("Phase3x selection did not require metric-anchored geometry")
if policy.get("test_set_used_for_selection") is not False:
    raise SystemExit("Phase3x selection provenance does not prove test isolation")
print(int(selected.removeprefix("step")))
PY
)"
if (( selected_step < CHECKPOINT_INTERVAL || selected_step > STEPS )); then
  echo "Invalid selected Phase3x step: ${selected_step}" >&2
  exit 1
fi
if (( selected_step % CHECKPOINT_INTERVAL != 0 )); then
  echo "Selected Phase3x step is outside the frozen 50-step checkpoint grid: ${selected_step}" >&2
  exit 1
fi
REPORT="reports/phase3x_step${selected_step}_multiseed.json"
printf 'running pid=%s selected_step=%s seeds=42,123,777\n' \
  "$$" "${selected_step}" > "${STATUS_FILE}"

checkpoint_for_step() {
  local run_name="$1"
  local wanted_step="$2"
  local checkpoint_root="${TRAIN_ROOT}/${run_name}/checkpoints"
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${checkpoint_root}" -maxdepth 1 -name '*.ckpt' -print 2>/dev/null \
      | grep -E "[-=]0*${wanted_step}\\.ckpt$" \
      | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected exactly one step-${wanted_step} checkpoint for ${run_name}; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

verify_training_config() {
  local run_name="$1"
  local config="${TRAIN_ROOT}/${run_name}/.hydra/config.yaml"
  [[ -f "${config}" ]] || { echo "Missing training config: ${config}" >&2; return 1; }
  .venv/bin/python - "${config}" <<'PY'
import math
import sys
import yaml

cfg = yaml.safe_load(open(sys.argv[1], encoding="utf-8"))
model = cfg["model"]
net = model["net"]
expected = {
    "freeze": (net["freeze"], "hint_camera_depth_no_local"),
    "coverage": (model["nav3r_point_coverage_weight"], 0.10),
    "coverage_normalization": (model["nav3r_point_coverage_normalization"], "origin_scale"),
    "pose_global": (model["nav3r_pose_global_scale_loss_weight"], 0.50),
    "depth_global": (model["nav3r_depth_global_scale_weight"], 0.10),
    "surface_normal": (model["nav3r_surface_normal_weight"], 0.05),
    "anti_forgetting": (model["anti_forgetting_weight"], 500.0),
    "anti_forgetting_mode": (model["anti_forgetting_mode"], "relative_rms"),
    "camera_lr_multiplier": (model["camera_head_lr_multiplier"], 0.30),
    "warmup_fraction": (model["scheduler_warmup_fraction"], 0.10),
    "preserve_group_ratios": (model["scheduler_preserve_group_ratios"], True),
    "learning_rate": (model["optimizer"]["lr"], 5e-6),
    "warmup_start_lr": (model["scheduler"]["warmup_start_lr"], 5e-7),
    "eta_min": (model["scheduler"]["eta_min"], 5e-7),
}
for name, (actual, wanted) in expected.items():
    if isinstance(wanted, float):
        ok = math.isclose(float(actual), wanted, rel_tol=0.0, abs_tol=1e-12)
    else:
        ok = actual == wanted
    if not ok:
        raise SystemExit(f"Phase3x config mismatch {name}: {actual!r} != {wanted!r}")
print("PHASE3X_REPLICATION_CONFIG_OK")
PY
}

train_seed() {
  local seed="$1"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  if checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null 2>&1; then
    checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
    verify_training_config "${run_name}"
    echo "Reuse completed ${run_name}; evaluate step ${selected_step}"
    return
  fi
  if [[ -d "${TRAIN_ROOT}/${run_name}" ]]; then
    echo "Partial Phase3x run exists without a verified step-${STEPS} checkpoint: ${run_name}" >&2
    exit 1
  fi

  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS="${STEPS}" \
  PHASE3_CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}" \
  PHASE3_COVERAGE_WEIGHT=0.10 \
  PHASE3_COVERAGE_NORMALIZATION=origin_scale \
  PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0 \
  PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
  PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
  PHASE3_SURFACE_NORMAL_WEIGHT=0.05 \
  PHASE3_ANTI_FORGETTING_WEIGHT=500.0 \
  PHASE3_ANTI_FORGETTING_MODE=relative_rms \
  PHASE3_ANTI_FORGETTING_SCALE_FLOOR=1e-3 \
  PHASE3_LEARNING_RATE=5e-6 \
  PHASE3_CAMERA_LR_MULTIPLIER=0.30 \
  PHASE3_SCHEDULER_WARMUP_FRACTION=0.10 \
  PHASE3_SCHEDULER_WARMUP_START_LR=5e-7 \
  PHASE3_SCHEDULER_ETA_MIN=5e-7 \
  PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true \
  PHASE3_FREEZE_MODE=hint_camera_depth_no_local \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${seed}"

  checkpoint_for_step "${run_name}" "${STEPS}" >/dev/null
  checkpoint_for_step "${run_name}" "${selected_step}" >/dev/null
  verify_training_config "${run_name}"
}

export_and_evaluate() {
  local seed="$1"
  local run_name="phase3_${VARIANT}_seed${seed}_n${STEPS}"
  local checkpoint
  checkpoint="$(checkpoint_for_step "${run_name}" "${selected_step}")"
  local export_dir="${EXPORT_ROOT}/${run_name}_step${selected_step}"
  local weights="${export_dir}/model.safetensors"
  local output="${EVAL_ROOT}/val_${run_name}_step${selected_step}"
  mkdir -p "${export_dir}"
  if [[ ! -f "${weights}" ]]; then
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${checkpoint}" \
      --output_safetensors "${weights}" \
      --verify_strict \
      --in_chans 6 \
      --local_hint_fusion \
      --local_hint_hidden_dim 64
  fi
  local config="${TRAIN_ROOT}/${run_name}/.hydra/config.yaml"
  cp "${config}" "${export_dir}/training_config.yaml"
  sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
    > "${export_dir}/provenance.sha256"

  if [[ ! -f "${output}/HM3D/metrics.json" ]]; then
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
      --weights "${weights}" \
      --output_dir "${output}" \
      --no_save_artifacts
  fi
}

for seed in "${REPLICATION_SEEDS[@]}"; do
  train_seed "${seed}"
  export_and_evaluate "${seed}"
done

seed42_metrics="${EVAL_ROOT}/val_phase3_${VARIANT}_seed42_n${STEPS}_step${selected_step}/HM3D/metrics.json"
seed123_metrics="${EVAL_ROOT}/val_phase3_${VARIANT}_seed123_n${STEPS}_step${selected_step}/HM3D/metrics.json"
seed777_metrics="${EVAL_ROOT}/val_phase3_${VARIANT}_seed777_n${STEPS}_step${selected_step}/HM3D/metrics.json"
for required in "${seed42_metrics}" "${seed123_metrics}" "${seed777_metrics}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3x seed metrics: ${required}" >&2; exit 1; }
done

set +e
.venv/bin/python scripts/summarize_phase3_multiseed.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "${BASELINE}" \
  --require-metric-anchored \
  --required-seed 42 \
  --required-seed 123 \
  --required-seed 777 \
  --seed "42=${seed42_metrics}" \
  --seed "123=${seed123_metrics}" \
  --seed "777=${seed777_metrics}" \
  --output "${REPORT}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${summary_status}"
fi
printf '%s selected_step=%s summary_status=%s report=%s\n' \
  "${FINAL_STATE}" "${selected_step}" "${summary_status}" "${REPORT}" \
  > "${STATUS_FILE}"
echo "PHASE3X_SELECTED_MULTISEED_COMPLETE summary_status=${summary_status}"
exit "${summary_status}"
