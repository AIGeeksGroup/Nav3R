#!/usr/bin/env bash
set -euo pipefail

# Reproduce the two independently trained checkpoints behind the Phase3u
# seed-42 interpolation candidate, then apply the frozen camera-head blend to
# seeds 123 and 777.  Evaluating one mixed seed under different evaluation
# seeds would not test training robustness because validation is deterministic.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../.project-root" ]]; then
  cd "${SCRIPT_DIR}/.."
elif [[ -f "${SCRIPT_DIR}/../../.project-root" ]]; then
  cd "${SCRIPT_DIR}/../.."
else
  echo "Cannot locate Nav3R repository root from ${SCRIPT_DIR}" >&2
  exit 1
fi
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

EVAL_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
BASELINE="${EVAL_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
REPORT="reports/phase3u_camera_alpha030_multiseed.json"
LOCK="${EVAL_ROOT}/phase3u_camera_alpha030_multiseed.lock"
STATUS_FILE="${EVAL_ROOT}/phase3u_camera_alpha030_multiseed.status"
ALPHA="0.30"
REPLICATION_SEEDS=(123 777)
FINAL_STATE="failed"

mkdir -p "${EVAL_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3u camera interpolation multiseed run is already claimed." >&2
  exit 75
fi

cleanup() {
  code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT
printf 'running pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${BASELINE}" \
  "${EVAL_ROOT}/val_phase3u_camera_alpha030_seed42/HM3D/metrics.json"; do
  if [[ ! -f "${required}" ]]; then
    echo "Missing required artifact: ${required}" >&2
    exit 1
  fi
done

train_variant() {
  local seed="$1"
  local variant="$2"
  local freeze_mode="$3"
  local wanted_step="$4"
  local run_name="phase3_${variant}_seed${seed}_n100"
  local checkpoint_root="logs/phase3_train/runs/${run_name}/checkpoints"

  if find "${checkpoint_root}" -maxdepth 1 -name '*.ckpt' -print 2>/dev/null \
      | grep -Eq "[-=]0*${wanted_step}\\.ckpt$"; then
    echo "Reuse ${run_name} step ${wanted_step}"
    return
  fi
  if [[ -d "logs/phase3_train/runs/${run_name}" ]]; then
    echo "Partial run exists without required step ${wanted_step}: ${run_name}" >&2
    exit 1
  fi

  PHASE3_VARIANT="${variant}" \
  PHASE3_STEPS=100 \
  PHASE3_CHECKPOINT_INTERVAL=25 \
  PHASE3_COVERAGE_WEIGHT=0.10 \
  PHASE3_COVERAGE_NORMALIZATION=origin_scale \
  PHASE3_POSE_SCALE_DRIFT_WEIGHT=0.0 \
  PHASE3_POSE_GLOBAL_SCALE_WEIGHT=0.50 \
  PHASE3_DEPTH_GLOBAL_SCALE_WEIGHT=0.10 \
  PHASE3_SURFACE_NORMAL_WEIGHT=0.05 \
  PHASE3_ANTI_FORGETTING_WEIGHT=0.001 \
  PHASE3_LEARNING_RATE=1e-5 \
  PHASE3_FREEZE_MODE="${freeze_mode}" \
  PHASE3_DETERMINISTIC=true \
  CUBLAS_WORKSPACE_CONFIG=:4096:8 \
    bash scripts/run_phase3_optimization.sh train-long "${seed}"
}

checkpoint_for_step() {
  local run_name="$1"
  local wanted_step="$2"
  local checkpoint_root="logs/phase3_train/runs/${run_name}/checkpoints"
  local matches=()
  while IFS= read -r checkpoint; do
    [[ -n "${checkpoint}" ]] && matches+=("${checkpoint}")
  done < <(
    find "${checkpoint_root}" -maxdepth 1 -name '*.ckpt' -print \
      | grep -E "[-=]0*${wanted_step}\\.ckpt$" \
      | sort
  )
  if [[ "${#matches[@]}" -ne 1 ]]; then
    echo "Expected exactly one step-${wanted_step} checkpoint for ${run_name}; found ${#matches[@]}" >&2
    return 1
  fi
  printf '%s\n' "${matches[0]}"
}

export_step() {
  local seed="$1"
  local variant="$2"
  local step="$3"
  local run_name="phase3_${variant}_seed${seed}_n100"
  local checkpoint
  checkpoint="$(checkpoint_for_step "${run_name}" "${step}")"
  local output_dir="${EXPORT_ROOT}/${run_name}_step${step}"
  local weights="${output_dir}/model.safetensors"
  mkdir -p "${output_dir}"
  if [[ ! -f "${weights}" ]]; then
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${checkpoint}" \
      --output_safetensors "${weights}" \
      --verify_strict \
      --in_chans 6 \
      --local_hint_fusion \
      --local_hint_hidden_dim 64
  fi
  local config="logs/phase3_train/runs/${run_name}/.hydra/config.yaml"
  if [[ -f "${config}" ]]; then
    cp "${config}" "${output_dir}/training_config.yaml"
    sha256sum "${checkpoint}" "${weights}" "${output_dir}/training_config.yaml" \
      > "${output_dir}/provenance.sha256"
  else
    sha256sum "${checkpoint}" "${weights}" > "${output_dir}/provenance.sha256"
  fi
}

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

for seed in "${REPLICATION_SEEDS[@]}"; do
  # Donor: camera-capable Phase3p step 25. Base: camera-frozen Phase3r step 50.
  # Both retain the original n=100 scheduler and checkpoint cadence so their
  # early checkpoints are comparable to the selected seed-42 artifacts.
  train_variant "${seed}" phase3p_scale_strength hint_camera_depth 25
  export_step "${seed}" phase3p_scale_strength 25
  train_variant "${seed}" phase3r_hint_depth hint_depth 50
  export_step "${seed}" phase3r_hint_depth 50

  base="${EXPORT_ROOT}/phase3_phase3r_hint_depth_seed${seed}_n100_step50/model.safetensors"
  donor="${EXPORT_ROOT}/phase3_phase3p_scale_strength_seed${seed}_n100_step25/model.safetensors"
  mixed_dir="${EXPORT_ROOT}/phase3u_camera_interpolation/seed${seed}_alpha030"
  mixed="${mixed_dir}/model.safetensors"
  metrics_dir="${EVAL_ROOT}/val_phase3u_camera_alpha030_seed${seed}"
  mkdir -p "${mixed_dir}"
  if [[ ! -f "${mixed}" ]]; then
    .venv/bin/python scripts/mix_safetensors_by_prefix.py \
      --base "${base}" \
      --donor "${donor}" \
      --donor-prefix net.camera_head. \
      --donor-alpha "${ALPHA}" \
      --output "${mixed}"
  fi
  sha256sum "${base}" "${donor}" "${mixed}" "${mixed}.json" \
    > "${mixed_dir}/provenance.sha256"
  if [[ ! -f "${metrics_dir}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${eval_common[@]}" \
      --weights "${mixed}" \
      --output_dir "${metrics_dir}"
  fi
done

set +e
.venv/bin/python scripts/summarize_phase3_multiseed.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --baseline "${BASELINE}" \
  --require-metric-anchored \
  --seed "42=${EVAL_ROOT}/val_phase3u_camera_alpha030_seed42/HM3D/metrics.json" \
  --seed "123=${EVAL_ROOT}/val_phase3u_camera_alpha030_seed123/HM3D/metrics.json" \
  --seed "777=${EVAL_ROOT}/val_phase3u_camera_alpha030_seed777/HM3D/metrics.json" \
  --output "${REPORT}"
summary_status=$?
set -e

if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${summary_status}"
fi
printf '%s summary_status=%s report=%s\n' \
  "${FINAL_STATE}" "${summary_status}" "${REPORT}" > "${STATUS_FILE}"
echo "PHASE3U_CAMERA_ALPHA030_MULTISEED_COMPLETE summary_status=${summary_status}"
exit "${summary_status}"
