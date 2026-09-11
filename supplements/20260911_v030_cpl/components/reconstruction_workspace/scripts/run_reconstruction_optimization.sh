#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

ACTION="${1:-help}"
PHASE1_RUN="n050_f020_q099_g005_lr1e5_s100_v8"
PHASE1_WEIGHTS="experiments/train_mvsplat_20260721/${PHASE1_RUN}/model.safetensors"
PHASE2_RUN="phase2_maskconf_guarded_pose_s100"
PHASE2_TRAIN_ROOT="logs/phase2_train/runs/${PHASE2_RUN}"
PHASE2_ROOT="experiments/phase2_train_20260721/${PHASE2_RUN}"
PHASE2_WEIGHTS="${PHASE2_ROOT}/model.safetensors"
VAL_ROOT="experiments/recon_phase2_20260721"
VAL_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"

eval_common=(
  --data_root data/processed_hm3d
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no_save_artifacts
)

case "${ACTION}" in
  make-val-split)
    .venv/bin/python scripts/create_hm3d_scene_split.py \
      --data-root data/processed_hm3d \
      --output-dir configs/data_splits \
      --name hm3d_nav3r_v1 \
      --val-count 6 \
      --seed nav3r-hm3d-validation-v1
    ;;

  train-phase2)
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python stream3r/train.py \
      experiment=nav3r/nav3r \
      logger=csv \
      trainer.accelerator=gpu \
      trainer.devices=1 \
      trainer.strategy=auto \
      trainer.plugins=null \
      trainer.max_epochs=1 \
      +trainer.limit_train_batches=100 \
      trainer.limit_val_batches=1.0 \
      trainer.num_sanity_val_steps=0 \
      trainer.accumulate_grad_batches=1 \
      trainer.precision=bf16-mixed \
      trainer.log_every_n_steps=10 \
      callbacks.rich_progress_bar=null \
      callbacks.model_summary=null \
      callbacks.early_stopping=null \
      callbacks.model_checkpoint.save_top_k=1 \
      data.num_views=8 \
      data.num_views_val=8 \
      data.data_module.num_workers=8 \
      data.data_module.num_workers_val=1 \
      model.pretrained="${PHASE1_WEIGHTS}" \
      model.pretrained_hint_gate_override=null \
      model.nav3r_prior_source=mvsplat \
      model.net.in_chans=6 \
      model.nav3r_hint_confidence_mode=mask_confidence \
      model.nav3r_mvsplat_adaptive_depth=true \
      model.nav3r_mvsplat_reference_baseline=4.5 \
      model.nav3r_mvsplat_depth_adaptation_lower_ratio=0.6 \
      model.nav3r_mvsplat_depth_adaptation_upper_ratio=1.8 \
      model.nav3r_pose_noise_translation_std=0.02 \
      model.nav3r_pose_noise_rotation_deg_std=1.0 \
      model.nav3r_pose_noise_probability=0.5 \
      model.optimizer.lr=1e-5 \
      task_name=phase2_train \
      paths.run_folder_name="${PHASE2_RUN}" \
      test=false
    ;;

  export-phase2)
    CHECKPOINT="$(find "${PHASE2_TRAIN_ROOT}/checkpoints" -maxdepth 1 -name '*.ckpt' | sort | tail -n 1)"
    if [[ -z "${CHECKPOINT}" ]]; then
      echo "No checkpoint found under ${PHASE2_TRAIN_ROOT}/checkpoints" >&2
      exit 1
    fi
    mkdir -p "${PHASE2_ROOT}"
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${CHECKPOINT}" \
      --output_safetensors "${PHASE2_WEIGHTS}" \
      --verify_strict \
      --in_chans 6
    ;;

  eval-val-baseline)
    .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_common[@]}" \
      --split train \
      --scene_list_file "${VAL_MANIFEST}" \
      --weights "${PHASE1_WEIGHTS}" \
      --output_dir "${VAL_ROOT}/val_phase1_fixed_binary" \
      --in_chans 5 \
      --hint_confidence_mode binary \
      --no-mvsplat_adaptive_depth
    ;;

  eval-val-phase2)
    .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_common[@]}" \
      --split train \
      --scene_list_file "${VAL_MANIFEST}" \
      --weights "${PHASE2_WEIGHTS}" \
      --output_dir "${VAL_ROOT}/val_maskconf_guarded_pose_s100_clean" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --mvsplat_adaptive_depth \
      --mvsplat_reference_baseline 4.5 \
      --mvsplat_depth_scale_min 0.5 \
      --mvsplat_depth_scale_max 2.0 \
      --mvsplat_depth_adaptation_lower_ratio 0.6 \
      --mvsplat_depth_adaptation_upper_ratio 1.8
    ;;

  eval-val-pose-noise)
    .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_common[@]}" \
      --split train \
      --scene_list_file "${VAL_MANIFEST}" \
      --weights "${PHASE2_WEIGHTS}" \
      --output_dir "${VAL_ROOT}/val_maskconf_guarded_pose_s100_noise_t002_r1_uncertainty_gate" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --mvsplat_adaptive_depth \
      --mvsplat_reference_baseline 4.5 \
      --mvsplat_depth_adaptation_lower_ratio 0.6 \
      --mvsplat_depth_adaptation_upper_ratio 1.8 \
      --pose_noise_translation_std 0.02 \
      --pose_noise_rotation_deg_std 1.0 \
      --pose_noise_seed 20260721 \
      --uncertainty_aware_hint_gate
    ;;

  select-val)
    .venv/bin/python scripts/select_reconstruction_candidate.py \
      --scene-manifest "${VAL_MANIFEST}" \
      --baseline "phase1_fixed=${VAL_ROOT}/val_phase1_fixed_binary/HM3D/metrics.json" \
      --candidate "continuous_replaces_mask=${VAL_ROOT}/val_cont_fixed_clean_s100/HM3D/metrics.json" \
      --candidate "mask_plus_confidence_guarded=${VAL_ROOT}/val_maskconf_guarded_pose_s100_clean/HM3D/metrics.json" \
      --accuracy-tolerance 0.005 \
      --output "${VAL_ROOT}/selection.json"
    ;;

  final-test-pair)
    bash scripts/run_final_phase2_test_pair.sh
    ;;

  *)
    cat <<'EOF'
Usage:
  scripts/run_reconstruction_optimization.sh make-val-split
  scripts/run_reconstruction_optimization.sh train-phase2
  scripts/run_reconstruction_optimization.sh export-phase2
  scripts/run_reconstruction_optimization.sh eval-val-baseline
  scripts/run_reconstruction_optimization.sh eval-val-phase2
  scripts/run_reconstruction_optimization.sh eval-val-pose-noise
  scripts/run_reconstruction_optimization.sh select-val
  scripts/run_reconstruction_optimization.sh final-test-pair  # only after selection is frozen
EOF
    ;;
esac
