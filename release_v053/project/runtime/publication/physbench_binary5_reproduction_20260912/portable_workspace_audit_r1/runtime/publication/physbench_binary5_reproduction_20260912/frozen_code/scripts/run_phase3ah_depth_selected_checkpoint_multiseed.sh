#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

STEP=400
CAMERA_POLICY=input_both
VARIANT=phase3x_ratio_preserved_global
CORE_MANIFEST="reports/provenance/phase3ah_depth_selected_checkpoint_core.sha256"
SOURCE_SELECTION="reports/phase3_phase3x_ratio_preserved_global_seed42_n500_checkpoint_selection.json"
SOURCE_GLOBAL_REPORT="reports/phase3ae_input_camera_global_multiseed_calibrated.json"
SCENES="configs/data_splits/hm3d_nav3r_v1_val.txt"
STATE_ROOT="experiments/recon_phase3_20260721"
EXPORT_ROOT="experiments/phase3_train_20260721"
TRAIN_ROOT="logs/phase3_train/runs"
SEED42_SELECTION="reports/phase3ah_step400_seed42_input_camera_selection.json"
REPORT="reports/phase3ah_step400_input_camera_multiseed.json"
STATUS="${STATE_ROOT}/phase3ah_step400_input_camera_multiseed.status"
LOCK="${STATE_ROOT}/phase3ah_step400_input_camera_multiseed.lock"
FINAL_STATE=failed

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ah is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == failed ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS}"

sha256sum --check --strict "${CORE_MANIFEST}"
.venv/bin/python - "${SOURCE_SELECTION}" "${STEP}" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
step = int(sys.argv[2])
records = payload.get("candidates", [])
best = min(records, key=lambda item: float(item["metrics"]["depth_global_log_scale_error"]))
if best.get("name") != f"step{step}":
    raise SystemExit(
        f"Frozen Phase3ah step is no longer the depth-global optimum: {best.get('name')}"
    )
PY

checkpoint_for_seed() {
  local seed="$1"
  local path="${TRAIN_ROOT}/phase3_${VARIANT}_seed${seed}_n500/checkpoints/000-00000${STEP}.ckpt"
  [[ -f "${path}" ]] || { echo "Missing seed ${seed} step ${STEP}: ${path}" >&2; return 1; }
  printf '%s\n' "${path}"
}

weights_for_seed() {
  local seed="$1"
  local export_dir="${EXPORT_ROOT}/phase3_${VARIANT}_seed${seed}_n500_step${STEP}"
  local weights="${export_dir}/model.safetensors"
  local checkpoint
  checkpoint="$(checkpoint_for_seed "${seed}")"
  mkdir -p "${export_dir}"
  if [[ ! -f "${weights}" ]]; then
    .venv/bin/python nav3r/export_fp32_safetensors.py \
      --checkpoint_file "${checkpoint}" \
      --output_safetensors "${weights}" \
      --verify_strict \
      --in_chans 6 \
      --local_hint_fusion \
      --local_hint_hidden_dim 64
  fi
  cp "${TRAIN_ROOT}/phase3_${VARIANT}_seed${seed}_n500/.hydra/config.yaml" \
    "${export_dir}/training_config.yaml"
  sha256sum "${checkpoint}" "${weights}" "${export_dir}/training_config.yaml" \
    > "${export_dir}/provenance.sha256"
  printf '%s\n' "${weights}"
}

evaluate_seed() {
  local seed="$1"
  local weights="$2"
  local output="${STATE_ROOT}/val_phase3ah_${VARIANT}_seed${seed}_n500_step${STEP}_${CAMERA_POLICY}"
  if [[ ! -f "${output}/HM3D/metrics.json" ]]; then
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
      --geometry_camera_policy "${CAMERA_POLICY}" \
      --weights "${weights}" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      --output_dir "${output}" \
      --no_save_artifacts
  fi
  printf '%s\n' "${output}/HM3D/metrics.json"
}

declare -A METRICS
printf 'evaluating_seed=42 step=%s pid=%s\n' "${STEP}" "$$" > "${STATUS}"
seed42_weights="$(weights_for_seed 42 | tail -n 1)"
METRICS[42]="$(evaluate_seed 42 "${seed42_weights}" | tail -n 1)"
set +e
.venv/bin/python scripts/select_input_camera_global_checkpoint.py \
  --scene-manifest "${SCENES}" \
  --camera-policy "${CAMERA_POLICY}" \
  --baseline "${STATE_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json" \
  --same-policy-phase1 "${STATE_ROOT}/val_phase3ae_phase1_input_both/HM3D/metrics.json" \
  --candidate "${METRICS[42]}" \
  --checkpoint "step${STEP}" \
  --output "${SEED42_SELECTION}"
seed42_status=$?
set -e
if [[ "${seed42_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
  printf 'complete_no_candidate seed=42 step=%s report=%s\n' \
    "${STEP}" "${SEED42_SELECTION}" > "${STATUS}"
  exit 2
elif [[ "${seed42_status}" -ne 0 ]]; then
  exit "${seed42_status}"
fi

for seed in 123 777; do
  printf 'evaluating_seed=%s step=%s pid=%s\n' "${seed}" "${STEP}" "$$" > "${STATUS}"
  weights="$(weights_for_seed "${seed}" | tail -n 1)"
  METRICS[${seed}]="$(evaluate_seed "${seed}" "${weights}" | tail -n 1)"
done

set +e
.venv/bin/python scripts/summarize_input_camera_multiseed_calibrated.py \
  --scene-manifest "${SCENES}" \
  --camera-policy "${CAMERA_POLICY}" \
  --baseline "${STATE_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json" \
  --same-policy-phase1 "${STATE_ROOT}/val_phase3ae_phase1_input_both/HM3D/metrics.json" \
  --seed "42=${METRICS[42]}" \
  --seed "123=${METRICS[123]}" \
  --seed "777=${METRICS[777]}" \
  --source-report "${SOURCE_GLOBAL_REPORT}" \
  --scope "depth_global_selected_step400_new_gpu_evaluation" \
  --output "${REPORT}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
else
  exit "${summary_status}"
fi
printf '%s step=%s report=%s\n' "${FINAL_STATE}" "${STEP}" "${REPORT}" > "${STATUS}"
exit "${summary_status}"
