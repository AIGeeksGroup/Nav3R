#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

SEED="${PHASE3N_SEED:-42}"
STEPS="${PHASE3N_STEPS:-500}"
INTERVAL="${PHASE3N_CHECKPOINT_INTERVAL:-100}"
VARIANT="${PHASE3N_VARIANT:-phase3n_det_origin_cov015}"
COVERAGE_WEIGHT="${PHASE3N_COVERAGE_WEIGHT:-0.15}"
COVERAGE_NORMALIZATION="${PHASE3N_COVERAGE_NORMALIZATION:-origin_scale}"
COVERAGE_DIRECTION="${PHASE3N_COVERAGE_DIRECTION:-completion}"
POSE_SCALE_DRIFT_WEIGHT="${PHASE3N_POSE_SCALE_DRIFT_WEIGHT:-0.0}"
POSE_GLOBAL_SCALE_WEIGHT="${PHASE3N_POSE_GLOBAL_SCALE_WEIGHT:-0.0}"
DEPTH_GLOBAL_SCALE_WEIGHT="${PHASE3N_DEPTH_GLOBAL_SCALE_WEIGHT:-0.0}"
ANTI_FORGETTING_WEIGHT="${PHASE3N_ANTI_FORGETTING_WEIGHT:-1e-4}"
LEARNING_RATE="${PHASE3N_LEARNING_RATE:-1e-5}"
SURFACE_NORMAL_WEIGHT="${PHASE3N_SURFACE_NORMAL_WEIGHT:-0.0}"
FREEZE_MODE="${PHASE3N_FREEZE_MODE:-hint_camera_depth}"
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${STEPS}"
TRAIN_ROOT="logs/phase3_train/runs/${RUN_NAME}"
EVAL_ROOT="experiments/recon_phase3_20260721"
SELECTION="reports/${RUN_NAME}_checkpoint_selection.json"
BASELINE_METRICS="${PHASE3N_BASELINE_METRICS:-${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json}"
REQUIRE_METRIC_ANCHORED="${PHASE3N_REQUIRE_METRIC_ANCHORED:-false}"

if [[ "${PHASE3N_SKIP_TRAIN:-false}" != "true" ]]; then
  PHASE3_VARIANT="${VARIANT}" \
  PHASE3_STEPS="${STEPS}" \
  PHASE3_CHECKPOINT_INTERVAL="${INTERVAL}" \
  PHASE3_COVERAGE_WEIGHT="${COVERAGE_WEIGHT}" \
  PHASE3_COVERAGE_NORMALIZATION="${COVERAGE_NORMALIZATION}" \
  PHASE3_COVERAGE_DIRECTION="${COVERAGE_DIRECTION}" \
  PHASE3_POSE_SCALE_DRIFT_WEIGHT="${POSE_SCALE_DRIFT_WEIGHT}" \
  PHASE3_POSE_GLOBAL_SCALE_WEIGHT="${POSE_GLOBAL_SCALE_WEIGHT}" \
  PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT="${DEPTH_GLOBAL_SCALE_WEIGHT}" \
  PHASE3_ANTI_FORGETTING_WEIGHT="${ANTI_FORGETTING_WEIGHT}" \
  PHASE3_LEARNING_RATE="${LEARNING_RATE}" \
  PHASE3_SURFACE_NORMAL_WEIGHT="${SURFACE_NORMAL_WEIGHT}" \
  PHASE3_FREEZE_MODE="${FREEZE_MODE}" \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${SEED}"
fi

selection_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --baseline "phase1_fixed=${BASELINE_METRICS}"
  --raw-tolerance 0.005
  --raw-nc-tolerance 0.01
  --consistency-metric-tolerance 0.05
  --min-raw-improvement 0.02
  --output "${SELECTION}"
)
if [[ "${REQUIRE_METRIC_ANCHORED}" == "true" ]]; then
  selection_args+=(--require-metric-anchored)
fi

while IFS= read -r checkpoint; do
  step="$(basename "${checkpoint}" | sed -E 's/.*-([0-9]+)\.ckpt/\1/; s/^0+//')"
  step="${step:-0}"
  name="step${step}"
  export_dir="experiments/phase3_train_20260721/${RUN_NAME}_${name}"
  weights="${export_dir}/model.safetensors"
  if [[ ! -f "${weights}" ]]; then
    mkdir -p "${export_dir}"
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${checkpoint}" \
      --output_safetensors "${weights}" \
      --verify_strict \
      --in_chans 6 \
      --local_hint_fusion \
      --local_hint_hidden_dim 64
  fi
  if [[ -f "${TRAIN_ROOT}/.hydra/config.yaml" ]]; then
    cp "${TRAIN_ROOT}/.hydra/config.yaml" "${export_dir}/training_config.yaml"
  fi
  provenance_files=("${checkpoint}" "${weights}")
  if [[ -f "${export_dir}/training_config.yaml" ]]; then
    provenance_files+=("${export_dir}/training_config.yaml")
  fi
  sha256sum "${provenance_files[@]}" > "${export_dir}/provenance.sha256"
  output="${EVAL_ROOT}/val_${RUN_NAME}_${name}"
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
  selection_args+=(--candidate "${name}=${output}/HM3D/metrics.json")
done < <(find "${TRAIN_ROOT}/checkpoints" -maxdepth 1 -name '*.ckpt' | sort)

set +e
.venv/bin/python scripts/select_phase3_candidate.py "${selection_args[@]}"
selection_status=$?
set -e

echo "PHASE3N_CHECKPOINT_PILOT_COMPLETE selection_status=${selection_status}"
exit "${selection_status}"
