#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

PHASE3AD_REPORT="reports/phase3ad_camera_component_ablation.json"
CORE_MANIFEST="reports/provenance/phase3ae_input_camera_global_multiseed_core.sha256"
BASELINE_WEIGHTS="experiments/train_mvsplat_20260721/n050_f020_q099_g005_lr1e5_s100_v8/model.safetensors"
BASELINE_METRICS="experiments/recon_phase3_20260721/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json"
SEED42_AUTHORITATIVE="experiments/recon_phase3_20260721/val_phase3_phase3x_ratio_preserved_global_seed42_n500_step50/HM3D/metrics.json"
STATE_ROOT="experiments/recon_phase3_20260721"
REPORT="reports/phase3ae_input_camera_global_multiseed.json"
STATUS="${STATE_ROOT}/phase3ae_input_camera_global_multiseed.status"
LOCK="${STATE_ROOT}/phase3ae_input_camera_global_multiseed.lock"
FINAL_STATE=failed

declare -A WEIGHTS=(
  [42]="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed42_n500_step50/model.safetensors"
  [123]="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed123_n500_step50/model.safetensors"
  [777]="experiments/phase3_train_20260721/phase3_phase3x_ratio_preserved_global_seed777_n500_step50/model.safetensors"
)

mkdir -p "${STATE_ROOT}"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ae input-camera global multi-seed evaluation is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == failed ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT

for required in "${PHASE3AD_REPORT}" "${CORE_MANIFEST}" \
  "${BASELINE_WEIGHTS}" "${BASELINE_METRICS}" "${SEED42_AUTHORITATIVE}" "${WEIGHTS[42]}" \
  "${WEIGHTS[123]}" "${WEIGHTS[777]}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3ae prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"

CAMERA_POLICY="$(.venv/bin/python - "${PHASE3AD_REPORT}" <<'PY'
import json, sys
payload = json.load(open(sys.argv[1], encoding="utf-8"))
if payload.get("status") != "complete":
    raise SystemExit("Phase3ae requires the complete Phase3ad report")
if payload.get("official_test_set_used") is not False:
    raise SystemExit("Phase3ad does not prove official-test isolation")
selected = payload.get("selected_production_camera_policy")
mapping = {
    "supplied_extrinsics": "input_extrinsics",
    "supplied_both": "input_both",
}
if selected not in mapping:
    raise SystemExit(f"Phase3ad selected no usable input-camera policy: {selected!r}")
print(mapping[selected])
PY
)"

DEFAULT_REFRESH_ROOT="${STATE_ROOT}/val_phase3ae_default_refactor_seed42_scene1"
printf 'verifying_predicted_default pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${DEFAULT_REFRESH_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    --data_root data/processed_hm3d \
    --split train \
    --scene_ids hm3d-66seV3BWPoX \
    --kf_every 1 \
    --max_views 8 \
    --prior_source mvsplat \
    --mvsplat_near 0.5 \
    --mvsplat_far 20.0 \
    --point_outlier_quantile 0.99 \
    --no-mvsplat_adaptive_depth \
    --weights "${WEIGHTS[42]}" \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --local_hint_fusion \
    --local_hint_hidden_dim 64 \
    --output_dir "${DEFAULT_REFRESH_ROOT}" \
    --no_save_artifacts
fi
.venv/bin/python scripts/verify_single_scene_metrics_refresh.py \
  --authoritative "${SEED42_AUTHORITATIVE}" \
  --refreshed "${DEFAULT_REFRESH_ROOT}/HM3D/metrics.json" \
  --weights "${WEIGHTS[42]}" \
  --scene-id hm3d-66seV3BWPoX \
  --tolerance 0

COMMON_ARGS=(
  --data_root data/processed_hm3d
  --split train
  --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt
  --kf_every 1
  --max_views 8
  --prior_source mvsplat
  --mvsplat_near 0.5
  --mvsplat_far 20.0
  --point_outlier_quantile 0.99
  --no-mvsplat_adaptive_depth
  --geometry_camera_policy "${CAMERA_POLICY}"
  --no_save_artifacts
)

PHASE1_ROOT="${STATE_ROOT}/val_phase3ae_phase1_${CAMERA_POLICY}"
printf 'running_phase1_same_policy pid=%s policy=%s\n' "$$" "${CAMERA_POLICY}" > "${STATUS}"
if [[ ! -f "${PHASE1_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON_ARGS[@]}" \
    --weights "${BASELINE_WEIGHTS}" \
    --in_chans 5 \
    --hint_confidence_mode binary \
    --output_dir "${PHASE1_ROOT}"
fi

summary_args=(
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt
  --camera-policy "${CAMERA_POLICY}"
  --baseline "${BASELINE_METRICS}"
  --same-policy-phase1 "${PHASE1_ROOT}/HM3D/metrics.json"
  --output "${REPORT}"
)
for seed in 42 123 777; do
  output="${STATE_ROOT}/val_phase3ae_phase3x_seed${seed}_${CAMERA_POLICY}"
  printf 'running_seed=%s pid=%s policy=%s\n' "${seed}" "$$" "${CAMERA_POLICY}" > "${STATUS}"
  if [[ ! -f "${output}/HM3D/metrics.json" ]]; then
    CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
      "${COMMON_ARGS[@]}" \
      --weights "${WEIGHTS[${seed}]}" \
      --in_chans 6 \
      --hint_confidence_mode mask_confidence \
      --local_hint_fusion \
      --local_hint_hidden_dim 64 \
      --output_dir "${output}"
  fi
  summary_args+=(--seed "${seed}=${output}/HM3D/metrics.json")
done

set +e
.venv/bin/python scripts/summarize_input_camera_multiseed.py "${summary_args[@]}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  FINAL_STATE=complete_candidate
elif [[ "${summary_status}" -eq 2 ]]; then
  FINAL_STATE=complete_no_candidate
else
  exit "${summary_status}"
fi
printf '%s summary_status=%s report=%s policy=%s\n' \
  "${FINAL_STATE}" "${summary_status}" "${REPORT}" "${CAMERA_POLICY}" > "${STATUS}"
exit "${summary_status}"
