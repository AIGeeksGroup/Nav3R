#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
PARENT_PID="${1:-921506}"
STATE_ROOT="experiments/recon_phase3_20260721"
LOCK_DIR="${STATE_ROOT}/phase3r_post_action.lock"
STATUS_FILE="${STATE_ROOT}/phase3r_post_action.status"
PHASE3R_STATUS="${STATE_ROOT}/phase3r_hint_depth_bg.status"
PHASE3R_REPORT="reports/phase3_phase3r_hint_depth_seed42_n100_checkpoint_selection.json"

if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "post-action watcher already claimed" >&2
  exit 0
fi

printf 'waiting_for_phase3r pid=%s\n' "${PARENT_PID}" > "${STATUS_FILE}"
while kill -0 "${PARENT_PID}" 2>/dev/null; do
  sleep 60
done

if [[ ! -f "${PHASE3R_STATUS}" || ! -f "${PHASE3R_REPORT}" ]]; then
  printf 'phase3r_incomplete status_file=%s report=%s\n' \
    "$([[ -f "${PHASE3R_STATUS}" ]] && echo present || echo missing)" \
    "$([[ -f "${PHASE3R_REPORT}" ]] && echo present || echo missing)" \
    > "${STATUS_FILE}"
  exit 2
fi

selected="$(.venv/bin/python - "${PHASE3R_REPORT}" <<'PY'
import json
import sys

value = json.load(open(sys.argv[1], encoding="utf-8")).get("selected")
if isinstance(value, dict):
    value = value.get("name")
print("" if value is None else value)
PY
)"

if [[ -n "${selected}" ]]; then
  printf 'phase3r_candidate_ready selected=%s\n' "${selected}" > "${STATUS_FILE}"
  exit 0
fi

printf 'phase3r_no_candidate launching_phase3s\n' > "${STATUS_FILE}"
set +e
bash scripts/run_phase3s_coverage_refinement.sh
phase3s_status=$?
set -e
if [[ "${phase3s_status}" -ne 0 ]]; then
  printf 'phase3s_complete status=%s no_candidate\n' "${phase3s_status}" > "${STATUS_FILE}"
  exit "${phase3s_status}"
fi

printf 'phase3s_candidate_ready launching_multiseed\n' > "${STATUS_FILE}"
set +e
bash scripts/run_phase3s_selected_multiseed.sh \
  reports/phase3s_coverage_refinement_seed42_n50_selection.json
multiseed_status=$?
set -e
if [[ "${multiseed_status}" -ne 0 ]]; then
  printf 'phase3s_multiseed_complete status=%s rejected\n' "${multiseed_status}" > "${STATUS_FILE}"
  exit "${multiseed_status}"
fi

read -r coverage_tag selected_steps < <(.venv/bin/python - <<'PY'
import json
import re

report = "reports/phase3s_coverage_refinement_seed42_n50_selection.json"
selected = json.load(open(report, encoding="utf-8")).get("selected")
if isinstance(selected, dict):
    selected = selected.get("name")
match = re.fullmatch(r"cov(\d{4})_step(\d+)", str(selected or ""))
if not match:
    raise SystemExit(f"Invalid Phase3s selection: {selected!r}")
print(match.group(1), int(match.group(2)))
PY
)
candidate_label="phase3s_cov${coverage_tag}_seed42_n${selected_steps}"
candidate_run="phase3_phase3s_cov${coverage_tag}_multiseed_seed42_n${selected_steps}"
candidate_weights="experiments/phase3_train_20260721/${candidate_run}_step${selected_steps}/model.safetensors"
candidate_clean="${STATE_ROOT}/val_${candidate_run}_step${selected_steps}/HM3D/metrics.json"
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

multiseed_report="reports/phase3s_cov${coverage_tag}_multiseed_n${selected_steps}.json"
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
