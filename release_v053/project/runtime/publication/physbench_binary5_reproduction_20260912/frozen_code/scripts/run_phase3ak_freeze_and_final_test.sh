#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

CANDIDATE_WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
CLEAN_METRICS="experiments/recon_phase3_20260721/val_phase3ah_phase3x_ratio_preserved_global_seed42_n500_step400_input_both/HM3D/metrics.json"
MULTISEED_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
ROBUSTNESS_REPORT="reports/phase3ak_phase3ah_real_pose_robustness_seed42.json"
FROZEN_MANIFEST="reports/frozen_reconstruction_candidate.json"

# The freezer independently revalidates every gate, artifact hash, native model
# config, residual-bank provenance, and official-test isolation.  If Phase3ak is
# not accepted this command exits nonzero and the official test is never opened.
.venv/bin/python scripts/freeze_reconstruction_candidate.py \
  --label phase3ah_seed42_step400 \
  --weights "${CANDIDATE_WEIGHTS}" \
  --clean-metrics "${CLEAN_METRICS}" \
  --multiseed-report "${MULTISEED_REPORT}" \
  --robustness-report "${ROBUSTNESS_REPORT}" \
  --canonical-seed 42 \
  --minimum-accepted-residual-scale 0.1 \
  --output "${FROZEN_MANIFEST}"

# This runner owns the atomic single-use lock and refuses a second completed run.
exec bash scripts/run_frozen_reconstruction_final_test.sh "${FROZEN_MANIFEST}"
