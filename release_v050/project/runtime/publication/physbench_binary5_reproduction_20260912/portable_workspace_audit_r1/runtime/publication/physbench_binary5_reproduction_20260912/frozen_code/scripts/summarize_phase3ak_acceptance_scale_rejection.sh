#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

STATE_ROOT="experiments/recon_phase3_20260721"
PARENT_CLEAN="${STATE_ROOT}/val_phase3ae_phase1_input_both/HM3D/metrics.json"
CANDIDATE_CLEAN="${STATE_ROOT}/val_phase3ah_phase3x_ratio_preserved_global_seed42_n500_step400_input_both/HM3D/metrics.json"
PARENT_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
CANDIDATE_WEIGHTS="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step400/model.safetensors"
LOCAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
SCENE_MANIFEST="configs/data_splits/hm3d_nav3r_v1_val.txt"
RESIDUAL_BANK="configs/pose_residuals/hm3d_train_estimator_residuals_v1.json"
OUTPUT="reports/phase3ak_phase3ah_real_pose_acceptance_scale_rejection.json"
STATUS_FILE="${STATE_ROOT}/phase3ak_phase3ah_real_pose_robustness_seed42.status"

args=(
  --parent-clean "${PARENT_CLEAN}"
  --candidate-clean "${CANDIDATE_CLEAN}"
  --parent-weights "${PARENT_WEIGHTS}"
  --candidate-weights "${CANDIDATE_WEIGHTS}"
  --residual-source-weights "${PARENT_WEIGHTS}"
  --local-report "${LOCAL_REPORT}"
  --scene-manifest "${SCENE_MANIFEST}"
  --residual-bank "${RESIDUAL_BANK}"
  --required-scale 0.1
  --required-seed 20260721
  --required-seed 20260722
  --required-seed 20260723
  --acceptance-scale 0.1
  --comparison-mode global_candidate
  --output "${OUTPUT}"
)
for seed in 20260721 20260722 20260723; do
  args+=(
    --pair "0.1=${seed}=${STATE_ROOT}/phase3ai_phase1_input_both_trajectory_s0p1_noise${seed}/HM3D/metrics.json=${STATE_ROOT}/phase3ai_phase3ah_seed42_trajectory_s0p1_noise${seed}/HM3D/metrics.json"
  )
done

set +e
.venv/bin/python scripts/summarize_phase3ai_real_pose_robustness.py "${args[@]}"
summary_status=$?
set -e
if [[ "${summary_status}" -ne 2 ]]; then
  echo "Expected the pre-proven acceptance-scale rejection, got exit ${summary_status}" >&2
  exit 1
fi
printf 'complete_no_candidate_acceptance_scale report=%s\n' "${OUTPUT}" > "${STATUS_FILE}"
exit 0
