#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

WEIGHTS="experiments/phase3_train_20260721/phase3_phase3aa_bidirectional_accum2_global_seed42_n1000_step350/model.safetensors"
PREDICTED="experiments/recon_phase3_20260721/val_phase3ab_step350_predicted_repeat/HM3D/metrics.json"
SUPPLIED_BOTH="experiments/recon_phase3_20260721/val_phase3ac_step350_relative_input_pose_oracle/HM3D/metrics.json"
PHASE3AC_REPORT="reports/phase3ac_step350_relative_input_pose_oracle.json"
DECISION_POLICY="reports/phase3ab_postdiagnostic_decision_policy.json"
CORE_MANIFEST="reports/provenance/phase3ad_camera_component_core.sha256"
EXTRINSICS_ROOT="experiments/recon_phase3_20260721/val_phase3ad_step350_supplied_extrinsics"
INTRINSICS_ROOT="experiments/recon_phase3_20260721/val_phase3ad_step350_supplied_intrinsics"
REPORT="reports/phase3ad_camera_component_ablation.json"
STATUS="experiments/recon_phase3_20260721/phase3ad_camera_component_ablation.status"
LOCK="experiments/recon_phase3_20260721/phase3ad_camera_component_ablation.lock"
FINAL_STATE=failed

mkdir -p experiments/recon_phase3_20260721
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ad camera-component ablation is already claimed." >&2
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

for required in "${WEIGHTS}" "${PREDICTED}" "${SUPPLIED_BOTH}" \
  "${PHASE3AC_REPORT}" "${DECISION_POLICY}" "${CORE_MANIFEST}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3ad prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"
.venv/bin/python - "${PHASE3AC_REPORT}" "${DECISION_POLICY}" <<'PY'
import json, sys
diagnostic = json.load(open(sys.argv[1], encoding="utf-8"))
policy = json.load(open(sys.argv[2], encoding="utf-8"))
if diagnostic.get("status") != "complete":
    raise SystemExit("Phase3ad requires the complete Phase3ac diagnostic")
if diagnostic.get("pose_is_dominant_geometry_blocker") is not True:
    raise SystemExit("Phase3ac does not authorize camera-component isolation")
if diagnostic.get("official_test_set_used") is not False:
    raise SystemExit("Phase3ac does not prove official-test isolation")
if policy.get("status") != "preregistered_while_phase3ab_is_running":
    raise SystemExit("Missing preregistered post-diagnostic decision policy")
PY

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
  --in_chans 6
  --hint_confidence_mode mask_confidence
  --local_hint_fusion
  --local_hint_hidden_dim 64
  --no-mvsplat_adaptive_depth
  --weights "${WEIGHTS}"
  --no_save_artifacts
)

printf 'running_supplied_extrinsics pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${EXTRINSICS_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON_ARGS[@]}" \
    --diagnostic_camera_component supplied_extrinsics \
    --output_dir "${EXTRINSICS_ROOT}"
fi

printf 'running_supplied_intrinsics pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${INTRINSICS_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON_ARGS[@]}" \
    --diagnostic_camera_component supplied_intrinsics \
    --output_dir "${INTRINSICS_ROOT}"
fi

.venv/bin/python scripts/summarize_camera_component_ablation.py \
  --predicted "${PREDICTED}" \
  --supplied-extrinsics "${EXTRINSICS_ROOT}/HM3D/metrics.json" \
  --supplied-intrinsics "${INTRINSICS_ROOT}/HM3D/metrics.json" \
  --supplied-both "${SUPPLIED_BOTH}" \
  --output "${REPORT}"

FINAL_STATE=complete
printf 'complete report=%s\n' "${REPORT}" > "${STATUS}"
echo "PHASE3AD_CAMERA_COMPONENT_ABLATION_COMPLETE"
