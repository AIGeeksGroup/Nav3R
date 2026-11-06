#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

ACTION="${1:-help}"
SEED="${2:-42}"
STEPS="${PHASE3_STEPS:-1000}"
VARIANT="${PHASE3_VARIANT:-local_consistency_empirical}"
COVERAGE_WEIGHT="${PHASE3_COVERAGE_WEIGHT:-0.0}"
COVERAGE_SAMPLES="${PHASE3_COVERAGE_SAMPLES:-1024}"
COVERAGE_NORMALIZATION="${PHASE3_COVERAGE_NORMALIZATION:-evaluator}"
COVERAGE_DIRECTION="${PHASE3_COVERAGE_DIRECTION:-completion}"
POSE_SCALE_DRIFT_WEIGHT="${PHASE3_POSE_SCALE_DRIFT_WEIGHT:-0.0}"
POSE_GLOBAL_SCALE_WEIGHT="${PHASE3_POSE_GLOBAL_SCALE_WEIGHT:-0.0}"
DEPTH_GLOBAL_SCALE_WEIGHT="${PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT:-0.0}"
ANTI_FORGETTING_WEIGHT="${PHASE3_ANTI_FORGETTING_WEIGHT:-1e-4}"
ANTI_FORGETTING_MODE="${PHASE3_ANTI_FORGETTING_MODE:-absolute}"
ANTI_FORGETTING_SCALE_FLOOR="${PHASE3_ANTI_FORGETTING_SCALE_FLOOR:-1e-3}"
LEARNING_RATE="${PHASE3_LEARNING_RATE:-1e-5}"
CAMERA_LR_MULTIPLIER="${PHASE3_CAMERA_LR_MULTIPLIER:-1.0}"
SCHEDULER_WARMUP_FRACTION="${PHASE3_SCHEDULER_WARMUP_FRACTION:-null}"
SCHEDULER_WARMUP_START_LR="${PHASE3_SCHEDULER_WARMUP_START_LR:-1e-6}"
SCHEDULER_ETA_MIN="${PHASE3_SCHEDULER_ETA_MIN:-1e-6}"
SCHEDULER_PRESERVE_GROUP_RATIOS="${PHASE3_SCHEDULER_PRESERVE_GROUP_RATIOS:-false}"
LOCAL_GATE_CALIBRATION_WEIGHT="${PHASE3_LOCAL_GATE_CALIBRATION_WEIGHT:-0.0}"
LOCAL_GATE_RELIABILITY_SCALE="${PHASE3_LOCAL_GATE_RELIABILITY_SCALE:-0.1}"
LOCAL_GATE_TARGET_AGGREGATION="${PHASE3_LOCAL_GATE_TARGET_AGGREGATION:-mean_pixel_reliability}"
POSE_RESIDUAL_SAMPLING="${PHASE3_POSE_RESIDUAL_SAMPLING:-iid}"
POSE_UNCERTAINTY_FUSION="${PHASE3_POSE_UNCERTAINTY_FUSION:-false}"
POSE_UNCERTAINTY_MASS_PRESERVING="${PHASE3_POSE_UNCERTAINTY_MASS_PRESERVING:-false}"
POSE_UNCERTAINTY_TRANSLATION_REFERENCE="${PHASE3_POSE_UNCERTAINTY_TRANSLATION_REFERENCE:-0.626469722201914}"
POSE_UNCERTAINTY_ROTATION_REFERENCE_DEG="${PHASE3_POSE_UNCERTAINTY_ROTATION_REFERENCE_DEG:-16.9579819781286}"
POSE_UNCERTAINTY_MIN_SCALE="${PHASE3_POSE_UNCERTAINTY_MIN_SCALE:-0.2}"
SURFACE_NORMAL_WEIGHT="${PHASE3_SURFACE_NORMAL_WEIGHT:-0.0}"
DETERMINISTIC="${PHASE3_DETERMINISTIC:-true}"
CHECKPOINT_INTERVAL="${PHASE3_CHECKPOINT_INTERVAL:-0}"
ACCUMULATE_GRAD_BATCHES="${PHASE3_ACCUMULATE_GRAD_BATCHES:-1}"
FREEZE_MODE="${PHASE3_FREEZE_MODE:-hint_camera_depth}"
export CUBLAS_WORKSPACE_CONFIG="${CUBLAS_WORKSPACE_CONFIG:-:4096:8}"
PHASE1_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
PHASE2_WEIGHTS="${PHASE3_PRETRAINED:-experiments/phase2_train_20260721/phase2_maskconf_guarded_pose_s100/model.safetensors}"
VAL_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
POSE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_pose_calibration.txt"
POSE_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
RUN_NAME="phase3_${VARIANT}_seed${SEED}_n${STEPS}"
TRAIN_ROOT="logs/phase3_train/runs/${RUN_NAME}"
EXPERIMENT_ROOT="experiments/phase3_train_20260721/${RUN_NAME}"
WEIGHTS="${EXPERIMENT_ROOT}/model.safetensors"
EVAL_ROOT="experiments/recon_phase3_20260721"

if ! [[ "${ACCUMULATE_GRAD_BATCHES}" =~ ^[1-9][0-9]*$ ]]; then
  echo "PHASE3_ACCUMULATE_GRAD_BATCHES must be a positive integer." >&2
  exit 1
fi

eval_phase3_common=(
  --data_root data/processed_hm3d
  --split train
  --scene_list_file "${VAL_MANIFEST}"
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --in_chans 6
  --hint_confidence_mode mask_confidence
  --local_hint_fusion
  --local_hint_hidden_dim 64
  --no-mvsplat_adaptive_depth
)

case "${ACTION}" in
  collect-pose-residuals)
    mkdir -p "$(dirname "${POSE_BANK}")"
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d \
      --split train \
      --scene_list_file "${POSE_MANIFEST}" \
      --kf_every 1 \
      --max_views 8 \
      --weights "${PHASE1_WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/pose_residual_calibration" \
      --in_chans 5 \
      --prior_source none \
      --hint_confidence_mode binary \
      --pose_residual_output "${POSE_BANK}" \
      --no_save_artifacts
    ;;

  eval-baseline-artifacts)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d \
      --split train \
      --scene_list_file "${VAL_MANIFEST}" \
      --kf_every 1 \
      --max_views 8 \
      --weights "${PHASE1_WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/val_phase1_fixed_binary" \
      --in_chans 5 \
      --prior_source mvsplat \
      --hint_confidence_mode binary \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --point_outlier_quantile 0.99 \
      --no-mvsplat_adaptive_depth
    ;;

  eval-baseline-scale-metrics)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d \
      --split train \
      --scene_list_file "${VAL_MANIFEST}" \
      --kf_every 1 \
      --max_views 8 \
      --weights "${PHASE1_WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics" \
      --in_chans 5 \
      --prior_source mvsplat \
      --hint_confidence_mode binary \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --point_outlier_quantile 0.99 \
      --no-mvsplat_adaptive_depth \
      --no_save_artifacts
    ;;

  eval-baseline-empirical-pose)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      --data_root data/processed_hm3d \
      --split train \
      --scene_list_file "${VAL_MANIFEST}" \
      --kf_every 1 \
      --max_views 8 \
      --weights "${PHASE1_WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/val_phase1_fixed_binary_empirical_pose" \
      --in_chans 5 \
      --prior_source mvsplat \
      --hint_confidence_mode binary \
      --mvsplat_near 0.5 \
      --mvsplat_far 20.0 \
      --point_outlier_quantile 0.99 \
      --no-mvsplat_adaptive_depth \
      --pose_residual_bank "${POSE_BANK}" \
      --pose_residual_scale 1.0 \
      --pose_noise_probability 1.0 \
      --pose_noise_seed 20260721 \
      --no_save_artifacts
    ;;

  train-smoke|train-long)
    if [[ ! -f "${POSE_BANK}" ]]; then
      echo "Missing ${POSE_BANK}; run '$0 collect-pose-residuals' first." >&2
      exit 1
    fi
    LIMIT=5
    ACTIVE_RUN_NAME="${RUN_NAME}"
    if [[ "${ACTION}" == "train-long" ]]; then
      LIMIT="${STEPS}"
    else
      ACTIVE_RUN_NAME="phase3_smoke_${VARIANT}_seed${SEED}_n${LIMIT}"
    fi
    checkpoint_args=(callbacks.model_checkpoint.save_top_k=1)
    if [[ "${CHECKPOINT_INTERVAL}" -gt 0 ]]; then
      checkpoint_args=(
        callbacks.model_checkpoint.monitor=null
        callbacks.model_checkpoint.save_top_k=-1
        callbacks.model_checkpoint.every_n_train_steps="${CHECKPOINT_INTERVAL}"
        callbacks.model_checkpoint.every_n_epochs=null
        callbacks.model_checkpoint.save_on_train_epoch_end=false
      )
    fi
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python stream3r/train.py \
      experiment=nav3r/nav3r \
      logger=csv \
      seed="${SEED}" \
      trainer.accelerator=gpu \
      trainer.devices=1 \
      trainer.strategy=auto \
      trainer.plugins=null \
      trainer.max_epochs=1 \
      +trainer.limit_train_batches="${LIMIT}" \
      trainer.limit_val_batches=1.0 \
      trainer.num_sanity_val_steps=0 \
      trainer.accumulate_grad_batches="${ACCUMULATE_GRAD_BATCHES}" \
      trainer.precision=bf16-mixed \
      trainer.deterministic="${DETERMINISTIC}" \
      trainer.log_every_n_steps=10 \
      callbacks.rich_progress_bar=null \
      callbacks.model_summary=null \
      callbacks.early_stopping=null \
      "${checkpoint_args[@]}" \
      data.num_views=8 \
      data.num_views_val=8 \
      data.data_module.num_workers=8 \
      data.data_module.num_workers_val=1 \
      model.pretrained="${PHASE2_WEIGHTS}" \
      model.pretrained_hint_gate_override=null \
      model.net.in_chans=6 \
      model.net.freeze="${FREEZE_MODE}" \
      model.net.local_hint_fusion=true \
      model.net.local_hint_hidden_dim=64 \
      model.net.pose_uncertainty_fusion="${POSE_UNCERTAINTY_FUSION}" \
      model.net.pose_uncertainty_mass_preserving="${POSE_UNCERTAINTY_MASS_PRESERVING}" \
      model.net.pose_uncertainty_translation_reference="${POSE_UNCERTAINTY_TRANSLATION_REFERENCE}" \
      model.net.pose_uncertainty_rotation_reference_deg="${POSE_UNCERTAINTY_ROTATION_REFERENCE_DEG}" \
      model.net.pose_uncertainty_min_scale="${POSE_UNCERTAINTY_MIN_SCALE}" \
      model.nav3r_prior_source=mvsplat \
      model.nav3r_hint_confidence_mode=mask_confidence \
      model.nav3r_mvsplat_adaptive_depth=false \
      model.nav3r_pose_noise_translation_std=0.0 \
      model.nav3r_pose_noise_rotation_deg_std=0.0 \
      model.nav3r_pose_noise_probability=0.5 \
      model.nav3r_pose_residual_bank="${POSE_BANK}" \
      model.nav3r_pose_residual_scale=0.1 \
      model.nav3r_pose_residual_sampling="${POSE_RESIDUAL_SAMPLING}" \
      model.nav3r_pose_uncertainty_fusion="${POSE_UNCERTAINTY_FUSION}" \
      model.nav3r_pose_uncertainty_mass_preserving="${POSE_UNCERTAINTY_MASS_PRESERVING}" \
      model.nav3r_pose_uncertainty_translation_reference="${POSE_UNCERTAINTY_TRANSLATION_REFERENCE}" \
      model.nav3r_pose_uncertainty_rotation_reference_deg="${POSE_UNCERTAINTY_ROTATION_REFERENCE_DEG}" \
      model.nav3r_pose_uncertainty_min_scale="${POSE_UNCERTAINTY_MIN_SCALE}" \
      model.nav3r_global_pose_consistency_weight=0.1 \
      model.nav3r_pose_scale_drift_loss_weight="${POSE_SCALE_DRIFT_WEIGHT}" \
      model.nav3r_pose_global_scale_loss_weight="${POSE_GLOBAL_SCALE_WEIGHT}" \
      model.nav3r_depth_scale_consistency_weight=0.1 \
      model.nav3r_depth_global_scale_weight="${DEPTH_GLOBAL_SCALE_WEIGHT}" \
      model.nav3r_point_coverage_weight="${COVERAGE_WEIGHT}" \
      model.nav3r_surface_normal_weight="${SURFACE_NORMAL_WEIGHT}" \
      model.nav3r_point_coverage_samples="${COVERAGE_SAMPLES}" \
      model.nav3r_point_coverage_normalization="${COVERAGE_NORMALIZATION}" \
      model.nav3r_point_coverage_direction="${COVERAGE_DIRECTION}" \
      model.anti_forgetting_weight="${ANTI_FORGETTING_WEIGHT}" \
      model.anti_forgetting_mode="${ANTI_FORGETTING_MODE}" \
      model.anti_forgetting_scale_floor="${ANTI_FORGETTING_SCALE_FLOOR}" \
      model.camera_head_lr_multiplier="${CAMERA_LR_MULTIPLIER}" \
      model.scheduler_warmup_fraction="${SCHEDULER_WARMUP_FRACTION}" \
      model.optimizer.lr="${LEARNING_RATE}" \
      model.scheduler.warmup_start_lr="${SCHEDULER_WARMUP_START_LR}" \
      model.scheduler.eta_min="${SCHEDULER_ETA_MIN}" \
      model.scheduler_preserve_group_ratios="${SCHEDULER_PRESERVE_GROUP_RATIOS}" \
      model.nav3r_local_gate_calibration_weight="${LOCAL_GATE_CALIBRATION_WEIGHT}" \
      model.nav3r_local_gate_reliability_scale="${LOCAL_GATE_RELIABILITY_SCALE}" \
      model.nav3r_local_gate_target_aggregation="${LOCAL_GATE_TARGET_AGGREGATION}" \
      task_name=phase3_train \
      paths.run_folder_name="${ACTIVE_RUN_NAME}" \
      test=false
    ;;

  export)
    CHECKPOINT="$(find "${TRAIN_ROOT}/checkpoints" -maxdepth 1 -name '*.ckpt' | sort | tail -n 1)"
    if [[ -z "${CHECKPOINT}" ]]; then
      echo "No checkpoint found under ${TRAIN_ROOT}/checkpoints" >&2
      exit 1
    fi
    mkdir -p "${EXPERIMENT_ROOT}"
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${CHECKPOINT}" \
      --output_safetensors "${WEIGHTS}" \
      --verify_strict \
      --in_chans 6 \
      --local_hint_fusion \
      --local_hint_hidden_dim 64
    ;;

  eval-val)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_phase3_common[@]}" \
      --weights "${WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/val_${RUN_NAME}" \
      --no_save_artifacts
    ;;

  eval-val-empirical-pose)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_phase3_common[@]}" \
      --weights "${WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/val_${RUN_NAME}_empirical_pose" \
      --pose_residual_bank "${POSE_BANK}" \
      --pose_residual_scale 1.0 \
      --pose_noise_probability 1.0 \
      --pose_noise_seed 20260721 \
      --no_save_artifacts
    ;;

  eval-val-artifacts)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_phase3_common[@]}" \
      --weights "${WEIGHTS}" \
      --output_dir "${EVAL_ROOT}/nav_${RUN_NAME}"
    ;;

  navigation-proxy)
    .venv/bin/python scripts/evaluate_navigation_proxy.py \
      --artifact-dir "${EVAL_ROOT}/nav_${RUN_NAME}/HM3D" \
      --output "${EVAL_ROOT}/nav_${RUN_NAME}/navigation_proxy.json" \
      --episodes-per-scene 20 \
      --resolution 0.20 \
      --min-goal-distance 2.0
    ;;

  navigation-proxy-baseline)
    .venv/bin/python scripts/evaluate_navigation_proxy.py \
      --artifact-dir "${EVAL_ROOT}/val_phase1_fixed_binary/HM3D" \
      --output "${EVAL_ROOT}/val_phase1_fixed_binary/navigation_proxy.json" \
      --episodes-per-scene 20 \
      --resolution 0.20 \
      --min-goal-distance 2.0
    ;;

  *)
    cat <<'EOF'
Usage:
  scripts/run_phase3_optimization.sh collect-pose-residuals
  scripts/run_phase3_optimization.sh eval-baseline-artifacts
  scripts/run_phase3_optimization.sh eval-baseline-scale-metrics
  scripts/run_phase3_optimization.sh eval-baseline-empirical-pose
  scripts/run_phase3_optimization.sh train-smoke [seed]
  scripts/run_phase3_optimization.sh train-long [seed]
  scripts/run_phase3_optimization.sh export [seed]
  scripts/run_phase3_optimization.sh eval-val [seed]
  scripts/run_phase3_optimization.sh eval-val-empirical-pose [seed]
  scripts/run_phase3_optimization.sh eval-val-artifacts [seed]
  scripts/run_phase3_optimization.sh navigation-proxy [seed]
  scripts/run_phase3_optimization.sh navigation-proxy-baseline

Set PHASE3_STEPS, PHASE3_PRETRAINED, PHASE3_COVERAGE_WEIGHT,
PHASE3_COVERAGE_DIRECTION,
PHASE3_POSE_SCALE_DRIFT_WEIGHT, and PHASE3_CHECKPOINT_INTERVAL to override the
phase-3 defaults.
EOF
    ;;
esac
