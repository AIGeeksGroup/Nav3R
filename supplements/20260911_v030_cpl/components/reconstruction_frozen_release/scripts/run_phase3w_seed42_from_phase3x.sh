#!/usr/bin/env bash
set -euo pipefail

# Start the seed-42 local-confidence sweep only from an accepted, provenance-
# complete Phase3x three-seed report.  The global parent remains frozen and
# only the patchwise local confidence gate is trainable in the child runner.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -f "${SCRIPT_DIR}/../.project-root" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
elif [[ -f "${SCRIPT_DIR}/../../.project-root" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  echo "Cannot locate Nav3R repository root from ${SCRIPT_DIR}" >&2
  exit 1
fi
cd "${REPO_ROOT}"
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

GLOBAL_REPORT="${PHASE3W_GLOBAL_MULTISEED_REPORT:-reports/phase3x_step50_multiseed.json}"
CORE_MANIFEST="${PHASE3W_CORE_HASH_MANIFEST:-reports/provenance/20260722_phase3w_seed42_core.sha256}"
LOCAL_RUNNER="scripts/immutable/run_phase3w_local_confidence_refinement_a93106b1.sh"
STATE_ROOT="experiments/recon_phase3_20260721"
LOCK="${STATE_ROOT}/phase3w_seed42_from_phase3x.lock"
STATUS_FILE="${STATE_ROOT}/phase3w_seed42_from_phase3x.status"
INPUT_PROVENANCE="reports/provenance/phase3w_seed42_inputs.sha256"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}" "$(dirname "${INPUT_PROVENANCE}")"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3w seed-42 transition is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT INT TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${GLOBAL_REPORT}" "${CORE_MANIFEST}" "${LOCAL_RUNNER}"; do
  [[ -f "${required}" ]] || { echo "Missing required Phase3w input: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"

mapfile -t parent_spec < <(.venv/bin/python - "${GLOBAL_REPORT}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
payload = json.loads(report_path.read_text(encoding="utf-8"))
required = {"42", "123", "777"}
if payload.get("all_seeds_eligible") is not True:
    raise SystemExit("Phase3x global report has not passed all three seeds")
if set(map(str, payload.get("required_seeds", []))) != required:
    raise SystemExit("Phase3x report does not enforce exactly seeds 42/123/777")
if payload.get("test_set_used_for_selection") is not False:
    raise SystemExit("Phase3x report does not prove official-test isolation")
if payload.get("require_metric_anchored") is not True:
    raise SystemExit("Phase3x report did not enforce metric-anchored geometry")

metrics_path = Path(payload["seed_metric_paths"]["42"])
record = payload["seed_artifact_provenance"]["42"]
weights_path = Path(record["weights_path"])
for path, expected in (
    (metrics_path, record["metrics_sha256"]),
    (weights_path, record["weights_sha256"]),
):
    if not path.is_file():
        raise SystemExit(f"Missing seed-42 Phase3x artifact: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise SystemExit(f"Seed-42 Phase3x artifact hash mismatch: {path}")

config_path = metrics_path.with_name("run_config.json")
config = json.loads(config_path.read_text(encoding="utf-8"))
recorded_weights = config.get("weights")
if not recorded_weights or Path(recorded_weights).resolve() != weights_path.resolve():
    raise SystemExit("Seed-42 Phase3x metrics do not resolve to declared weights")
print(metrics_path, weights_path, sep="\t")
PY
)
if [[ "${#parent_spec[@]}" -ne 1 ]]; then
  echo "Expected exactly one audited seed-42 parent specification." >&2
  exit 1
fi
IFS=$'\t' read -r PARENT_METRICS PARENT_WEIGHTS <<< "${parent_spec[0]}"

sha256sum "${GLOBAL_REPORT}" "${CORE_MANIFEST}" "${LOCAL_RUNNER}" \
  "${PARENT_METRICS}" "${PARENT_WEIGHTS}" "${BASH_SOURCE[0]}" \
  > "${INPUT_PROVENANCE}"
printf 'running pid=%s parent_weights=%s\n' "$$" "${PARENT_WEIGHTS}" > "${STATUS_FILE}"

set +e
PHASE3W_PARENT_WEIGHTS="${PARENT_WEIGHTS}" \
PHASE3W_PARENT_METRICS="${PARENT_METRICS}" \
PHASE3W_GLOBAL_BASELINE="${STATE_ROOT}/val_phase1_fixed_binary_scale_metrics/HM3D/metrics.json" \
  bash "${LOCAL_RUNNER}" 42
runner_status=$?
set -e
if [[ "${runner_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${runner_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${runner_status}"
fi
printf '%s runner_status=%s geometry_report=%s reliability_report=%s\n' \
  "${FINAL_STATE}" "${runner_status}" \
  "reports/phase3_phase3w_local_gate_calibrated_seed42_n100_checkpoint_selection.json" \
  "reports/phase3_phase3w_local_gate_calibrated_seed42_n100_local_confidence_selection.json" \
  > "${STATUS_FILE}"
echo "PHASE3W_SEED42_FROM_PHASE3X_COMPLETE runner_status=${runner_status}"
exit "${runner_status}"
