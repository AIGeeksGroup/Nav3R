#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

CANDIDATE_WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
CLEAN_METRICS="experiments/recon_phase3_20260721/val_phase3ah_phase3x_ratio_preserved_global_seed42_n500_step400_input_both/HM3D/metrics.json"
GLOBAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
REAL_POSE_REPORT="reports/phase3am_real_pose_raw_multiseed.json"
RESIDUAL_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
FROZEN_MANIFEST="reports/frozen_reconstruction_candidate_phase3am.json"

# The freezer independently verifies all 3x3 real-pose records, their native
# configs and weights, the three distinct long-training seeds, Raw gates,
# residual-bank isolation, and official-test isolation. A rejected or partial
# Phase3am report cannot produce a frozen manifest.
.venv/bin/python scripts/freeze_phase3am_reconstruction_candidate.py \
  --label phase3ah_seed42_step400_phase3am_raw_multiseed \
  --weights "${CANDIDATE_WEIGHTS}" \
  --clean-metrics "${CLEAN_METRICS}" \
  --global-report "${GLOBAL_REPORT}" \
  --real-pose-report "${REAL_POSE_REPORT}" \
  --residual-bank "${RESIDUAL_BANK}" \
  --canonical-seed 42 \
  --output "${FROZEN_MANIFEST}"

# The final runner owns the atomic one-use lock. This is the first operation in
# the workflow allowed to read the official test manifest.
exec bash scripts/run_frozen_reconstruction_final_test.sh "${FROZEN_MANIFEST}"
