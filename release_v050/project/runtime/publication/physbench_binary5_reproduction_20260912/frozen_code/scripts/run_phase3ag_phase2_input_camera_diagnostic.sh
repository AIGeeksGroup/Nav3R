#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

CORE_MANIFEST="reports/provenance/phase3ag_phase2_input_camera_diagnostic_core.sha256"
SCENES="configs/data_splits/hm3d_nav3r_v1_val.txt"
WEIGHTS="experiments/phase2_train_20260721/phase2_maskconf_guarded_pose_s100/model.safetensors"
STATE_ROOT="experiments/recon_phase3_20260721"
OUTPUT_ROOT="${STATE_ROOT}/val_phase3ag_phase2_maskconf_input_both"
REPORT="reports/phase3ag_phase2_input_camera_diagnostic.json"
STATUS="${STATE_ROOT}/phase3ag_phase2_input_camera_diagnostic.status"

sha256sum --check --strict "${CORE_MANIFEST}"
printf 'running_phase2_input_both pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${OUTPUT_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    --data_root data/processed_hm3d \
    --split train \
    --scene_list_file "${SCENES}" \
    --kf_every 1 \
    --max_views 8 \
    --prior_source mvsplat \
    --mvsplat_near 0.5 \
    --mvsplat_far 20.0 \
    --point_outlier_quantile 0.99 \
    --no-mvsplat_adaptive_depth \
    --geometry_camera_policy input_both \
    --weights "${WEIGHTS}" \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --output_dir "${OUTPUT_ROOT}" \
    --no_save_artifacts
fi

.venv/bin/python scripts/summarize_phase2_input_camera_diagnostic.py \
  --scene-manifest "${SCENES}" \
  --camera-policy input_both \
  --original-baseline "${STATE_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json" \
  --phase1 "${STATE_ROOT}/val_phase3ae_phase1_input_both/HM3D/metrics.json" \
  --phase2 "${OUTPUT_ROOT}/HM3D/metrics.json" \
  --phase3x "${STATE_ROOT}/val_phase3ae_phase3x_seed42_input_both/HM3D/metrics.json" \
  --output "${REPORT}"
printf 'complete report=%s\n' "${REPORT}" > "${STATUS}"
