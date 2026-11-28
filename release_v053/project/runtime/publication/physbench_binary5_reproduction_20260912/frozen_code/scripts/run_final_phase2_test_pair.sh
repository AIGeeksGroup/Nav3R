#!/usr/bin/env bash
set -euo pipefail

# This script is deliberately separate from validation/model-selection commands.
# Run it only after selection.json has frozen the candidate. It evaluates the
# phase-1 reference and the selected phase-2 model once under the same protocol.
cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

BASELINE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
SELECTED_WEIGHTS="experiments/phase2_train_20260721/phase2_maskconf_guarded_pose_s100/model.safetensors"
BASELINE_SHA256="a8150018a25bc572f50cfb7ba57d82b5cc8141746e679d1c7d48be36e57064ed"
SELECTED_SHA256="c4b9dbedd85e568539a48f765be4de781cedaa8ae525f670527e045938040916"
OUTPUT_ROOT="experiments/recon_phase2_20260721/final_test"

verify_sha256() {
  local expected="$1"
  local path="$2"
  printf '%s  %s\n' "${expected}" "${path}" | sha256sum --check --status
}

verify_sha256 "${BASELINE_SHA256}" "${BASELINE_WEIGHTS}"
verify_sha256 "${SELECTED_SHA256}" "${SELECTED_WEIGHTS}"

COMMON_ARGS=(
  --data_root data/processed_hm3d
  --split test
  --scene_list_file configs/data_splits/hm3d_nav3r_v1_test.txt
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no_save_artifacts
)

CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
  "${COMMON_ARGS[@]}" \
  --weights "${BASELINE_WEIGHTS}" \
  --output_dir "${OUTPUT_ROOT}/phase1_fixed_binary" \
  --in_chans 5 \
  --hint_confidence_mode binary \
  --no-mvsplat_adaptive_depth

CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
  "${COMMON_ARGS[@]}" \
  --weights "${SELECTED_WEIGHTS}" \
  --output_dir "${OUTPUT_ROOT}/phase2_maskconf_guarded" \
  --in_chans 6 \
  --hint_confidence_mode mask_confidence \
  --mvsplat_adaptive_depth \
  --mvsplat_reference_baseline 4.5 \
  --mvsplat_depth_scale_min 0.5 \
  --mvsplat_depth_scale_max 2.0 \
  --mvsplat_depth_adaptation_lower_ratio 0.6 \
  --mvsplat_depth_adaptation_upper_ratio 1.8

echo "FINAL_TEST_PAIR_COMPLETE"
