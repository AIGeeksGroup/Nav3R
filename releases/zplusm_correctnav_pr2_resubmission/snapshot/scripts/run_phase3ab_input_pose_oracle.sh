#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

WEIGHTS="experiments/phase3_train_20260721/phase3_phase3aa_bidirectional_accum2_global_seed42_n1000_step350/model.safetensors"
AUTHORITATIVE="experiments/recon_phase3_20260721/val_phase3_phase3aa_bidirectional_accum2_global_seed42_n1000_step350/HM3D/metrics.json"
DIAGNOSIS="reports/phase3aa_seed42_failure_diagnosis.json"
CORE_MANIFEST="reports/provenance/phase3ab_input_pose_oracle_core.sha256"
PREDICTED_ROOT="experiments/recon_phase3_20260721/val_phase3ab_step350_predicted_repeat"
ORACLE_ROOT="experiments/recon_phase3_20260721/val_phase3ab_step350_supplied_pose_oracle"
REPORT="reports/phase3ab_step350_input_pose_oracle.json"
STATUS="experiments/recon_phase3_20260721/phase3ab_input_pose_oracle.status"
LOCK="experiments/recon_phase3_20260721/phase3ab_input_pose_oracle.lock"
FINAL_STATE=failed

mkdir -p experiments/recon_phase3_20260721
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ab input-pose oracle is already claimed." >&2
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

for required in "${WEIGHTS}" "${AUTHORITATIVE}" "${DIAGNOSIS}" "${CORE_MANIFEST}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3ab prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"
.venv/bin/python - "${DIAGNOSIS}" <<'PY'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
if d.get("status") != "complete_no_candidate" or d.get("eligible_checkpoint_count") != 0:
    raise SystemExit("Phase3ab requires the complete rejected Phase3aa diagnosis")
next_diagnostic = d.get("next_diagnostic") or {}
if next_diagnostic.get("name") != "validation_input_pose_geometry_oracle":
    raise SystemExit("Phase3aa diagnosis does not authorize Phase3ab")
if next_diagnostic.get("official_test_set_used") is not False:
    raise SystemExit("Phase3aa diagnosis does not prove official-test isolation")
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

printf 'running_predicted_repeat pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${PREDICTED_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON_ARGS[@]}" --output_dir "${PREDICTED_ROOT}"
fi
.venv/bin/python scripts/verify_metrics_refresh.py \
  --authoritative "${AUTHORITATIVE}" \
  --refreshed "${PREDICTED_ROOT}/HM3D/metrics.json" \
  --weights "${WEIGHTS}" \
  --tolerance 0

printf 'running_supplied_pose_oracle pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${ORACLE_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    "${COMMON_ARGS[@]}" \
    --diagnostic_input_pose_geometry \
    --output_dir "${ORACLE_ROOT}"
fi
.venv/bin/python scripts/summarize_input_pose_geometry_oracle.py \
  --predicted "${PREDICTED_ROOT}/HM3D/metrics.json" \
  --oracle "${ORACLE_ROOT}/HM3D/metrics.json" \
  --output "${REPORT}"

FINAL_STATE=complete
printf 'complete report=%s\n' "${REPORT}" > "${STATUS}"
echo "PHASE3AB_INPUT_POSE_ORACLE_COMPLETE"
