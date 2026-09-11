#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

WEIGHTS="experiments/phase3_train_20260721/phase3_phase3aa_bidirectional_accum2_global_seed42_n1000_step350/model.safetensors"
REFERENCE="experiments/recon_phase3_20260721/val_phase3ab_step350_predicted_repeat/HM3D/metrics.json"
PHASE3AB_REPORT="reports/phase3ab_step350_input_pose_oracle.json"
GAUGE_AUDIT="reports/phase3ab_coordinate_gauge_audit.json"
CORE_MANIFEST="reports/provenance/phase3ac_relative_input_pose_oracle_recovery_core.sha256"
OUTPUT_ROOT="experiments/recon_phase3_20260721/val_phase3ac_step350_relative_input_pose_oracle"
REPORT="reports/phase3ac_step350_relative_input_pose_oracle.json"
STATUS="experiments/recon_phase3_20260721/phase3ac_relative_input_pose_oracle.status"
LOCK="experiments/recon_phase3_20260721/phase3ac_relative_input_pose_oracle.lock"
FINAL_STATE=failed

mkdir -p experiments/recon_phase3_20260721
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3ac relative-input-pose oracle is already claimed." >&2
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

for required in "${WEIGHTS}" "${REFERENCE}" "${PHASE3AB_REPORT}" \
  "${GAUGE_AUDIT}" "${CORE_MANIFEST}"; do
  [[ -f "${required}" ]] || { echo "Missing Phase3ac prerequisite: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"
.venv/bin/python - "${PHASE3AB_REPORT}" "${GAUGE_AUDIT}" <<'PY'
import json, sys
phase3ab = json.load(open(sys.argv[1], encoding="utf-8"))
audit = json.load(open(sys.argv[2], encoding="utf-8"))
if phase3ab.get("status") != "complete":
    raise SystemExit("Phase3ac requires the completed Phase3ab measurement")
if audit.get("status") != "complete_invalid_coordinate_gauge":
    raise SystemExit("Phase3ac requires the frozen coordinate-gauge audit")
decision = audit.get("scientific_decision") or {}
if decision.get("allowed_change") != "supplied camera coordinate gauge only":
    raise SystemExit("Phase3ac audit does not authorize the gauge-only correction")
if phase3ab.get("official_test_set_used") is not False:
    raise SystemExit("Phase3ab does not prove official-test isolation")
PY

printf 'running_relative_input_pose_oracle pid=%s\n' "$$" > "${STATUS}"
if [[ ! -f "${OUTPUT_ROOT}/HM3D/metrics.json" ]]; then
  CUDA_VISIBLE_DEVICES=0 .venv/bin/python nav3r/eval/in_domain.py \
    --data_root data/processed_hm3d \
    --split train \
    --scene_list_file configs/data_splits/hm3d_nav3r_v1_val.txt \
    --kf_every 1 \
    --max_views 8 \
    --prior_source mvsplat \
    --mvsplat_near 0.5 \
    --mvsplat_far 20.0 \
    --point_outlier_quantile 0.99 \
    --in_chans 6 \
    --hint_confidence_mode mask_confidence \
    --local_hint_fusion \
    --local_hint_hidden_dim 64 \
    --no-mvsplat_adaptive_depth \
    --weights "${WEIGHTS}" \
    --diagnostic_input_pose_geometry \
    --output_dir "${OUTPUT_ROOT}" \
    --no_save_artifacts
fi

.venv/bin/python scripts/summarize_input_pose_geometry_oracle.py \
  --predicted "${REFERENCE}" \
  --oracle "${OUTPUT_ROOT}/HM3D/metrics.json" \
  --output "${REPORT}"

FINAL_STATE=complete
printf 'complete report=%s\n' "${REPORT}" > "${STATUS}"
echo "PHASE3AC_RELATIVE_INPUT_POSE_ORACLE_COMPLETE"
