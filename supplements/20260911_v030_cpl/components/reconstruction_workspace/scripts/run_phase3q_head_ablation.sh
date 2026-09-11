#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

BASE="experiments/phase2_train_20260721/phase2_maskconf_guarded_pose_s100/model.safetensors"
DONOR="experiments/phase3_train_20260721/phase3_phase3p_scale_strength_seed42_n100_step25/model.safetensors"
BASELINE_METRICS="experiments/recon_phase3_20260721/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
DONOR_METRICS="experiments/recon_phase3_20260721/val_phase3_phase3p_scale_strength_seed42_n100_step25/HM3D/metrics.json"
ROOT="experiments/phase3_train_20260721/phase3q_head_ablation_step25"
EVAL_ROOT="experiments/recon_phase3_20260721"
REPORT="reports/phase3_phase3q_head_ablation_step25_selection.json"

for required in "${BASE}" "${DONOR}" "${BASELINE_METRICS}" "${DONOR_METRICS}"; do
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

build_and_eval() {
  local name="$1"
  shift
  local output_dir="${ROOT}/${name}"
  local weights="${output_dir}/model.safetensors"
  local metrics_dir="${EVAL_ROOT}/val_phase3q_head_ablation_${name}"
  mkdir -p "${output_dir}"
  if [[ ! -f "${weights}" ]]; then
    args=(
      --base "${BASE}"
      --donor "${DONOR}"
      --output "${weights}"
    )
    for prefix in "$@"; do
      args+=(--donor-prefix "${prefix}")
    done
    .venv/bin/python scripts/mix_safetensors_by_prefix.py "${args[@]}"
  fi
  sha256sum "${BASE}" "${DONOR}" "${weights}" "${weights}.json" \
    > "${output_dir}/provenance.sha256"
  if [[ ! -f "${metrics_dir}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_common[@]}" \
      --weights "${weights}" \
      --output_dir "${metrics_dir}"
  fi
}

# Donor-only tensors (the new local confidence gate) are always retained.
# Safetensors exported from the Lightning module use the ``net.`` prefix.
# The first variant therefore keeps only those donor-only tensors; the next
# three progressively isolate trained common modules.
build_and_eval local_gate_only net.__donor_only__
build_and_eval hint_only net.aggregator.hint_
build_and_eval hint_depth net.aggregator.hint_ net.depth_head.
build_and_eval hint_camera net.aggregator.hint_ net.camera_head.

set +e
.venv/bin/python scripts/select_phase3_candidate.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "phase1_fixed=${BASELINE_METRICS}" \
  --candidate "phase3p_step25=${DONOR_METRICS}" \
  --candidate "local_gate_only=${EVAL_ROOT}/val_phase3q_head_ablation_local_gate_only/HM3D/metrics.json" \
  --candidate "hint_only=${EVAL_ROOT}/val_phase3q_head_ablation_hint_only/HM3D/metrics.json" \
  --candidate "hint_depth=${EVAL_ROOT}/val_phase3q_head_ablation_hint_depth/HM3D/metrics.json" \
  --candidate "hint_camera=${EVAL_ROOT}/val_phase3q_head_ablation_hint_camera/HM3D/metrics.json" \
  --raw-tolerance 0.005 \
  --raw-nc-tolerance 0.01 \
  --consistency-metric-tolerance 0.05 \
  --min-raw-improvement 0.02 \
  --output "${REPORT}"
status=$?
set -e

echo "PHASE3Q_HEAD_ABLATION_COMPLETE selection_status=${status}"
exit "${status}"
