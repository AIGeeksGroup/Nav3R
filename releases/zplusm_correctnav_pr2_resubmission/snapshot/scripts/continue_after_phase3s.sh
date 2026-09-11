#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PHASE3S_PID="${1:?Usage: $0 PHASE3S_PID}"
STATE_ROOT="experiments/recon_phase3_20260721"
WATCH_LOCK="${STATE_ROOT}/phase3s_post_action.lock"
STATUS_FILE="${STATE_ROOT}/phase3s_post_action.status"
SELECTION_REPORT="reports/phase3s_coverage_refinement_seed42_n50_selection.json"

if ! mkdir "${WATCH_LOCK}" 2>/dev/null; then
  echo "Phase3s post-action watcher is already claimed." >&2
  exit 75
fi
trap 'rmdir "${WATCH_LOCK}" 2>/dev/null || true' EXIT

printf 'waiting_for_phase3s pid=%s\n' "${PHASE3S_PID}" > "${STATUS_FILE}"
while kill -0 "${PHASE3S_PID}" 2>/dev/null; do
  sleep 60
done
# The currently authoritative Phase3s process predates the embedded run lock.
rmdir "${STATE_ROOT}/phase3s_coverage_refinement.lock" 2>/dev/null || true

if [[ ! -f "${SELECTION_REPORT}" ]]; then
  printf 'phase3s_incomplete selection_report_missing\n' > "${STATUS_FILE}"
  exit 2
fi

set +e
selection_output="$(.venv/bin/python - "${SELECTION_REPORT}" <<'PY'
import json
import re
import sys

selected = json.load(open(sys.argv[1], encoding="utf-8")).get("selected")
if isinstance(selected, dict):
    selected = selected.get("name")
match = re.fullmatch(r"cov(\d{4})_step(\d+)", str(selected or ""))
if not match:
    raise SystemExit(f"No eligible Phase3s candidate: {selected!r}")
print(match.group(1), int(match.group(2)))
PY
)"
selection_parse_status=$?
set -e
if [[ "${selection_parse_status}" -ne 0 ]]; then
  printf 'phase3s_complete status=%s no_candidate\n' "${selection_parse_status}" > "${STATUS_FILE}"
  exit "${selection_parse_status}"
fi
read -r coverage_tag selected_steps <<< "${selection_output}"

printf 'phase3s_candidate_ready launching_multiseed\n' > "${STATUS_FILE}"
set +e
bash scripts/run_phase3s_selected_multiseed.sh "${SELECTION_REPORT}"
multiseed_status=$?
set -e
if [[ "${multiseed_status}" -ne 0 ]]; then
  printf 'phase3s_multiseed_complete status=%s rejected\n' "${multiseed_status}" > "${STATUS_FILE}"
  exit "${multiseed_status}"
fi

candidate_label="phase3s_cov${coverage_tag}_seed42_n${selected_steps}"
candidate_run="phase3_phase3s_cov${coverage_tag}_multiseed_seed42_n${selected_steps}"
candidate_weights="experiments/phase3_train_20260721/${candidate_run}_step${selected_steps}/model.safetensors"
candidate_clean="${STATE_ROOT}/val_${candidate_run}_step${selected_steps}/HM3D/metrics.json"
multiseed_report="reports/phase3s_cov${coverage_tag}_multiseed_n${selected_steps}.json"
if [[ ! -f "${candidate_weights}" || ! -f "${candidate_clean}" ]]; then
  printf 'phase3s_multiseed_passed candidate_artifact_missing\n' > "${STATUS_FILE}"
  exit 2
fi

printf 'phase3s_multiseed_passed launching_empirical_pose\n' > "${STATUS_FILE}"
set +e
bash scripts/run_phase3t_empirical_pose_robustness.sh \
  "${candidate_label}" "${candidate_weights}" "${candidate_clean}"
robustness_status=$?
set -e
if [[ "${robustness_status}" -ne 0 ]]; then
  printf 'phase3t_empirical_pose_complete status=%s rejected\n' "${robustness_status}" > "${STATUS_FILE}"
  exit "${robustness_status}"
fi

robustness_report="reports/phase3t_${candidate_label}_empirical_pose_robustness.json"
printf 'phase3t_empirical_pose_passed freezing_candidate\n' > "${STATUS_FILE}"
.venv/bin/python scripts/freeze_reconstruction_candidate.py \
  --label "${candidate_label}" \
  --weights "${candidate_weights}" \
  --clean-metrics "${candidate_clean}" \
  --multiseed-report "${multiseed_report}" \
  --robustness-report "${robustness_report}" \
  --output reports/frozen_reconstruction_candidate.json

printf 'reconstruction_candidate_frozen launching_final_test\n' > "${STATUS_FILE}"
set +e
bash scripts/run_frozen_reconstruction_final_test.sh \
  reports/frozen_reconstruction_candidate.json
final_test_status=$?
set -e
printf 'final_reconstruction_test_complete status=%s\n' "${final_test_status}" > "${STATUS_FILE}"
exit "${final_test_status}"
