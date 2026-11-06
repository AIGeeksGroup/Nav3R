#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

CORE_MANIFEST="reports/provenance/phase3ae_calibrated_summary_recovery_core.sha256"
SOURCE_REPORT="reports/phase3ae_input_camera_global_multiseed.json"
OUTPUT="reports/phase3ae_input_camera_global_multiseed_calibrated.json"
STATE_ROOT="experiments/recon_phase3_20260721"
STATUS="${STATE_ROOT}/phase3ae_calibrated_summary_recovery.status"

[[ -f "${CORE_MANIFEST}" ]] || { echo "Missing recovery manifest" >&2; exit 1; }
[[ -f "${SOURCE_REPORT}" ]] || { echo "Missing original Phase3ae report" >&2; exit 1; }
[[ ! -f "${OUTPUT}" ]] || { echo "Calibrated recovery report already exists" >&2; exit 1; }
sha256sum --check --strict "${CORE_MANIFEST}"
printf 'running_summary_only pid=%s\n' "$$" > "${STATUS}"

set +e
.venv/bin/python scripts/summarize_input_camera_multiseed_calibrated.py \
  --scene-manifest configs/data_splits/hm3d_nav3r_v1_val.txt \
  --camera-policy input_both \
  --baseline "${STATE_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json" \
  --same-policy-phase1 "${STATE_ROOT}/val_phase3ae_phase1_input_both/HM3D/metrics.json" \
  --seed "42=${STATE_ROOT}/val_phase3ae_phase3x_seed42_input_both/HM3D/metrics.json" \
  --seed "123=${STATE_ROOT}/val_phase3ae_phase3x_seed123_input_both/HM3D/metrics.json" \
  --seed "777=${STATE_ROOT}/val_phase3ae_phase3x_seed777_input_both/HM3D/metrics.json" \
  --source-report "${SOURCE_REPORT}" \
  --output "${OUTPUT}"
summary_status=$?
set -e
if [[ "${summary_status}" -eq 0 ]]; then
  printf 'complete_candidate report=%s\n' "${OUTPUT}" > "${STATUS}"
elif [[ "${summary_status}" -eq 2 ]]; then
  printf 'complete_no_candidate report=%s\n' "${OUTPUT}" > "${STATUS}"
else
  printf 'failed exit=%s\n' "${summary_status}" > "${STATUS}"
  exit "${summary_status}"
fi
exit "${summary_status}"
