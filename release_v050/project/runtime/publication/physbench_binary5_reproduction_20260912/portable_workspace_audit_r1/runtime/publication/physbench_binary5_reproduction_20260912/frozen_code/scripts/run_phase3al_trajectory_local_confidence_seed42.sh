#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
PHASE3AK_REPORT="reports/phase3ak_phase3ah_real_pose_acceptance_scale_rejection.json"
POLICY="reports/phase3al_trajectory_local_confidence_policy.json"
CORE_MANIFEST="reports/provenance/phase3al_trajectory_local_confidence_core.sha256"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
STATE_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
VARIANT="phase3al_trajectory_local_confidence"
RUN_NAME="phase3_${VARIANT}_seed42_n100"
PARENT_CLEAN="${STATE_ROOT}/val_phase3ah_phase3x_ratio_preserved_global_seed42_n500_step400_input_both/HM3D/metrics.json"
PARENT_WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
OUTPUT_REPORT="reports/phase3al_trajectory_local_confidence_seed42.json"
STATUS_FILE="${STATE_ROOT}/phase3al_trajectory_local_confidence_seed42.status"
LOCK="${STATE_ROOT}/phase3al_trajectory_local_confidence_seed42.lock"
FINAL_STATE=failed

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3al seed42 is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == failed ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${GLOBAL_REPORT}" "${PHASE3AK_REPORT}" "${POLICY}" "${CORE_MANIFEST}" \
  "${SCENE_MANIFEST}" "${POSE_BANK}" "${PARENT_CLEAN}" "${PARENT_WEIGHTS}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3al prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"

.venv/bin/python - "${GLOBAL_REPORT}" "${PHASE3AK_REPORT}" "${POLICY}" \
  "${PARENT_CLEAN}" "${PARENT_WEIGHTS}" <<'PY'
import hashlib, json, sys
from pathlib import Path

global_report = json.load(open(sys.argv[1], encoding="utf-8"))
rejection = json.load(open(sys.argv[2], encoding="utf-8"))
policy = json.load(open(sys.argv[3], encoding="utf-8"))
parent_clean = Path(sys.argv[4]).resolve()
parent_weights = Path(sys.argv[5]).resolve()
if (
    global_report.get("all_seeds_eligible") is not True
    or global_report.get("aggregate_incremental_improvement_at_least_0_5_percent") is not True
    or global_report.get("official_test_set_used") is not False
    or global_report.get("camera_policy") != "input_both"
):
    raise SystemExit("Phase3al requires accepted Phase3ah evidence")
record = global_report["seed_artifact_provenance"]["42"]
if Path(record["metrics_path"]).resolve() != parent_clean:
    raise SystemExit("Phase3al clean parent path mismatch")
if Path(record["weights_path"]).resolve() != parent_weights:
    raise SystemExit("Phase3al parent weights path mismatch")
for path, expected in (
    (parent_clean, record["metrics_sha256"]),
    (parent_weights, record["weights_sha256"]),
):
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise SystemExit(f"Phase3al frozen parent hash mismatch: {path}")
if (
    rejection.get("accepted") is not False
    or rejection.get("acceptance", {}).get("material_raw_gain") is not True
    or rejection.get("acceptance", {}).get("reliability_gate") is not False
    or len(rejection.get("scales", {}).get("0.1", {}).get("records", [])) != 3
    or rejection.get("official_test_set_used") is not False
):
    raise SystemExit("Phase3ak does not prove the Raw/reliability diagnosis")
if (
    policy.get("status") != "predeclared_before_training"
    or (policy.get("single_variable_change_from_phase3aj") or {}).get("parent_value")
    != "iid"
    or (policy.get("single_variable_change_from_phase3aj") or {}).get("candidate_value")
    != "trajectory"
    or (policy.get("selection_policy") or {}).get("no_checkpoint_search") is not True
    or (policy.get("selection_policy") or {}).get("no_hyperparameter_sweep") is not True
    or policy.get("official_test_set_used") is not False
    or policy.get("navigation_allowed") is not False
):
    raise SystemExit("Phase3al predeclared policy is incomplete or changed")
PY

checkpoint_for_step100() {
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${TRAIN_ROOT}/${RUN_NAME}/checkpoints" -maxdepth 1 -name '*.ckpt' -print 2>/dev/null \
      | grep -E '[-=]0*100\.ckpt$' | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected exactly one Phase3al step100 checkpoint; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

if ! checkpoint_for_step100 >/dev/null 2>&1; then
  [[ ! -d "${TRAIN_ROOT}/${RUN_NAME}" ]] || {
    echo "Partial Phase3al training directory exists: ${RUN_NAME}" >&2
    exit 1
  }
  printf 'training seed=42 horizon=100 sampling=trajectory pid=%s\n' "$$" > "${STATUS_FILE}"
  PHASE3_PRETRAINED="${PARENT_WEIGHTS}" \
  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS=100 \
  PHASE3_CHECKPOINT_INTERVAL=100 \
  PHASE3_COVERAGE_WEIGHT=0.10 \
  PHASE3_COVERAGE_NORMALIZATION=origin_scale \
  PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0 \
  PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
  PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
  PHASE3_SURFACE_NORMAL_WEIGHT=0.05 \
  PHASE3_ANTI_FORGETTING_WEIGHT=0.0 \
  PHASE3_ANTI_FORGETTING_MODE=relative_rms \
  PHASE3_LEARNING_RATE=1e-4 \
  PHASE3_CAMERA_LR_MULTIPLIER=1.0 \
  PHASE3_SCHEDULER_WARMUP_FRACTION=0.10 \
  PHASE3_SCHEDULER_WARMUP_START_LR=1e-5 \
  PHASE3_SCHEDULER_ETA_MIN=1e-5 \
  PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS=true \
  PHASE3_LOCAL_GATE_CALIBRATION_WEIGHT=0.05 \
  PHASE3_LOCAL_GATE_RELIABILITY_SCALE=0.10 \
  PHASE3_LOCAL_GATE_TARGET_AGGREGATION=patch_mean_error \
  PHASE3_POSE_RESIDUAL_SAMPLING=trajectory \
  PHASE3_FREEZE_MODE=local_hint_gate \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long 42
fi
checkpoint="$(checkpoint_for_step100)"

.venv/bin/python - "${TRAIN_ROOT}/${RUN_NAME}/.hydra/config.yaml" \
  "${PARENT_WEIGHTS}" <<'PY'
import sys, yaml
from pathlib import Path
c=yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")); m=c["model"]
checks={
 "seed": (int(c["seed"]),42),
 "limit_train_batches": (int(c["trainer"]["limit_train_batches"]),100),
 "max_epochs": (int(c["trainer"]["max_epochs"]),1),
 "freeze": (m["net"]["freeze"],"local_hint_gate"),
 "sampling": (m["nav3r_pose_residual_sampling"],"trajectory"),
 "probability": (float(m["nav3r_pose_noise_probability"]),0.5),
 "scale": (float(m["nav3r_pose_residual_scale"]),0.1),
 "target": (m["nav3r_local_gate_target_aggregation"],"patch_mean_error"),
 "calibration": (float(m["nav3r_local_gate_calibration_weight"]),0.05),
 "reliability_scale": (float(m["nav3r_local_gate_reliability_scale"]),0.1),
 "lr": (float(m["optimizer"]["lr"]),1e-4),
 "ratios": (bool(m["scheduler_preserve_group_ratios"]),True),
}
for name,(actual,expected) in checks.items():
 if actual != expected: raise SystemExit(f"Phase3al config mismatch {name}: {actual!r} != {expected!r}")
if Path(m["pretrained"]).resolve()!=Path(sys.argv[2]).resolve():
 raise SystemExit("Phase3al parent mismatch")
PY

export_dir="${EXPORT_ROOT}/${RUN_NAME}_step100"
weights="${export_dir}/model.safetensors"
mkdir -p "${export_dir}"
if [[ ! -f "${weights}" ]]; then
  .venv/bin/python nav3r/export_fp32_safetensors.py \
    --checkpoint_file "${checkpoint}" --output_safetensors "${weights}" \
    --verify_strict --in_chans 6 --local_hint_fusion --local_hint_hidden_dim 64
fi
cp "${TRAIN_ROOT}/${RUN_NAME}/.hydra/config.yaml" "${export_dir}/training_config.yaml"
sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
  > "${export_dir}/provenance.sha256"

common=(
  --data_root data/processed_hm3d --split train --scene_list_file "${SCENE_MANIFEST}"
  --kf_every 1 --max_views 8 --prior_source mvsplat --mvsplat_near 0.5
  --mvsplat_far 20.0 --point_outlier_quantile 0.99 --no-mvsplat_adaptive_depth
  --geometry_camera_policy input_both --in_chans 6
  --hint_confidence_mode mask_confidence --local_hint_fusion
  --local_hint_hidden_dim 64 --weights "${weights}" --no_save_artifacts
)
clean_output="${STATE_ROOT}/val_${RUN_NAME}_step100_input_both"
printf 'evaluating clean seed=42 step=100 pid=%s\n' "$$" > "${STATUS_FILE}"
if [[ ! -f "${clean_output}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${common[@]}" --output_dir "${clean_output}"
fi

summary_args=(
  --parent-clean "${PARENT_CLEAN}"
  --candidate-clean "${clean_output}/HM3D/metrics.json"
  --parent-weights "${PARENT_WEIGHTS}"
  --candidate-weights "${weights}"
  --global-report "${GLOBAL_REPORT}"
  --scene-manifest "${SCENE_MANIFEST}"
  --output "${OUTPUT_REPORT}"
)
for noise_seed in 20260721 20260722 20260723; do
  candidate_output="${STATE_ROOT}/phase3al_seed42_trajectory_s0p1_noise${noise_seed}"
  printf 'evaluating trajectory scale=0.1 noise_seed=%s pid=%s\n' \
    "${noise_seed}" "$$" > "${STATUS_FILE}"
  if [[ ! -f "${candidate_output}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${common[@]}" --pose_residual_bank "${POSE_BANK}" \
      --pose_residual_sampling trajectory --pose_residual_scale 0.1 \
      --pose_noise_probability 1.0 --pose_noise_seed "${noise_seed}" \
      --output_dir "${candidate_output}"
  fi
  parent_metrics="${STATE_ROOT}/phase3ai_phase3ah_seed42_trajectory_s0p1_noise${noise_seed}/HM3D/metrics.json"
  [[ -f "${parent_metrics}" ]] || { echo "Missing Phase3ak parent metrics: ${parent_metrics}" >&2; exit 1; }
  summary_args+=(--pair "${noise_seed}=${parent_metrics}=${candidate_output}/HM3D/metrics.json")
done

set +e
.venv/bin/python scripts/summarize_phase3al_trajectory_local_confidence.py \
  "${summary_args[@]}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
else
  exit "${summary_status}"
fi
printf '%s report=%s\n' "${FINAL_STATE}" "${OUTPUT_REPORT}" > "${STATUS_FILE}"
exit "${summary_status}"
