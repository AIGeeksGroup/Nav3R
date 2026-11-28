#!/usr/bin/env bash
set -euo pipefail

# Phase3q showed that the camera head recovers completeness but a full donor
# replacement damages normals and consistency.  Interpolate only the camera
# head into the strongest metric-safe Phase3r checkpoint and test the narrow
# range predicted to retain >=2% raw-accuracy improvement while closing the
# 0.5% raw-completeness gate.

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

BASE="experiments/phase3_train_20260721/phase3_phase3r_hint_depth_seed42_n100_step50/model.safetensors"
DONOR="experiments/phase3_train_20260721/phase3_phase3p_scale_strength_seed42_n100_step25/model.safetensors"
BASELINE_METRICS="experiments/recon_phase3_20260721/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
ROOT="experiments/phase3_train_20260721/phase3u_camera_interpolation"
EVAL_ROOT="experiments/recon_phase3_20260721"
REPORT="reports/phase3u_camera_interpolation_seed42_selection.json"
LOCK="${EVAL_ROOT}/phase3u_camera_interpolation.lock"
ALPHAS=(0.20 0.30 0.40)

if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3u camera interpolation is already claimed." >&2
  exit 75
fi
trap 'rmdir "${LOCK}" 2>/dev/null || true' EXIT

for required in "${BASE}" "${DONOR}" "${BASELINE_METRICS}"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required artifact: ${required}" >&2
    exit 1
  fi
done

eval_common=(
  --data_root data/processed_hm3d
  --split train
  --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt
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
  --no_save_artifacts
)

selection_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --baseline "phase1_fixed=${BASELINE_METRICS}"
  --raw-tolerance 0.005
  --raw-nc-tolerance 0.01
  --consistency-metric-tolerance 0.05
  --min-raw-improvement 0.02
  --require-metric-anchored
  --output "${REPORT}"
)

for alpha in "${ALPHAS[@]}"; do
  tag="$(awk -v value="${alpha}" 'BEGIN { printf "%03d", value * 100 }')"
  output_dir="${ROOT}/alpha${tag}"
  weights="${output_dir}/model.safetensors"
  metrics_dir="${EVAL_ROOT}/val_phase3u_camera_alpha${tag}_seed42"
  mkdir -p "${output_dir}"
  if [[ ! -f "${weights}" ]]; then
    .venv/bin/python scripts/mix_safetensors_by_prefix.py \
      --base "${BASE}" \
      --donor "${DONOR}" \
      --donor-prefix net.camera_head. \
      --donor-alpha "${alpha}" \
      --output "${weights}"
  fi
  sha256sum "${BASE}" "${DONOR}" "${weights}" "${weights}.json" \
    > "${output_dir}/provenance.sha256"
  if [[ ! -f "${metrics_dir}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_common[@]}" \
      --weights "${weights}" \
      --output_dir "${metrics_dir}"
  fi
  selection_args+=(
    --candidate "camera_alpha${tag}=${metrics_dir}/HM3D/metrics.json"
  )
done

set +e
.venv/bin/python scripts/select_phase3_candidate.py "${selection_args[@]}"
status=$?
set -e
echo "PHASE3U_CAMERA_INTERPOLATION_COMPLETE selection_status=${status}"
exit "${status}"
