#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ "$(basename "${SCRIPT_DIR}")" == "immutable" ]]; then
  REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
else
  REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
fi
cd "${REPO_ROOT}"
if [[ -f /root/l40s_env.sh ]]; then
  source /root/l40s_env.sh
fi

MULTISEED_REPORT="${PHASE3T_LOCAL_MULTISEED_REPORT:-reports/phase3w_local_confidence_multiseed.json}"
CORE_MANIFEST="${PHASE3T_CORE_HASH_MANIFEST:-reports/provenance/phase3t_from_phase3w_core.sha256}"
ROBUSTNESS_RUNNER="scripts/immutable/run_phase3t_empirical_pose_robustness_3cd82cd5.sh"
LABEL="${PHASE3T_LABEL:-phase3w_local_confidence_seed42}"
STATE_ROOT="experiments/recon_phase3_20260721"
LOCK="${STATE_ROOT}/phase3t_from_phase3w.lock"
STATUS_FILE="${STATE_ROOT}/phase3t_from_phase3w.status"
INPUT_PROVENANCE="reports/provenance/phase3t_from_phase3w_inputs.sha256"
FINAL_STATE="failed"

mkdir -p "${STATE_ROOT}" "$(dirname "${INPUT_PROVENANCE}")"
if ! mkdir "${LOCK}" 2>/dev/null; then
  echo "Phase3t transition is already claimed." >&2
  exit 75
fi
cleanup() {
  local code=$?
  if [[ "${FINAL_STATE}" == "failed" ]]; then
    printf 'failed exit=%s pid=%s\n' "${code}" "$$" > "${STATUS_FILE}"
  fi
  rmdir "${LOCK}" 2>/dev/null || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf 'running_preflight pid=%s\n' "$$" > "${STATUS_FILE}"

for required in "${MULTISEED_REPORT}" "${CORE_MANIFEST}" "${ROBUSTNESS_RUNNER}"; do
  [[ -f "${required}" ]] || { echo "Missing required Phase3t input: ${required}" >&2; exit 1; }
done
sha256sum --check --strict "${CORE_MANIFEST}"

mapfile -t canonical_spec < <(.venv/bin/python - "${MULTISEED_REPORT}" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

report_path = Path(sys.argv[1])
payload = json.loads(report_path.read_text(encoding="utf-8"))
required = {"42", "123", "777"}
if payload.get("all_seeds_eligible") is not True:
    raise SystemExit("Phase3w local-confidence report has not passed all seeds")
if int(payload.get("seed_count", 0)) != 3 or int(payload.get("eligible_seed_count", 0)) != 3:
    raise SystemExit("Phase3w report does not prove exactly three eligible seeds")
if set(map(str, payload.get("required_seeds", []))) != required:
    raise SystemExit("Phase3w report does not enforce exactly seeds 42/123/777")
if payload.get("test_set_used_for_selection") is not False:
    raise SystemExit("Phase3w report does not prove official-test isolation")
if payload.get("require_metric_anchored") is not True:
    raise SystemExit("Phase3w report did not enforce metric-anchored geometry")
if (payload.get("policy") or {}).get("all_seeds_must_pass_geometry_and_reliability") is not True:
    raise SystemExit("Phase3w report did not enforce geometry and reliability on every seed")
if int(payload.get("unique_weight_artifact_count", 0)) != 3:
    raise SystemExit("Phase3w report does not prove three distinct candidate weights")
if int(payload.get("unique_parent_weight_artifact_count", 0)) != 3:
    raise SystemExit("Phase3w report does not prove three distinct global parents")

provenance = payload.get("seed_artifact_provenance", {})
metric_paths = payload.get("seed_metric_paths", {})
if set(map(str, provenance)) != required or set(map(str, metric_paths)) != required:
    raise SystemExit("Phase3w report lacks exact per-seed provenance")
records = {str(item.get("name")): item for item in payload.get("seeds", [])}
if set(records) != required or not all(records[seed].get("eligible") is True for seed in required):
    raise SystemExit("Phase3w report contains an ineligible or missing seed record")

for seed in required:
    record = provenance[seed]
    for path_key, sha_key in (
        ("metrics_path", "metrics_sha256"),
        ("run_config_path", "run_config_sha256"),
        ("weights_path", "weights_sha256"),
    ):
        path = Path(record.get(path_key, ""))
        expected = record.get(sha_key)
        if not path.is_file() or not expected:
            raise SystemExit(f"Phase3w seed {seed} lacks {path_key} provenance")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != expected:
            raise SystemExit(f"Phase3w seed {seed} {path_key} hash mismatch")
    if Path(record["metrics_path"]).resolve() != Path(metric_paths[seed]).resolve():
        raise SystemExit(f"Phase3w seed {seed} metrics path is inconsistent")
    config = json.loads(Path(record["run_config_path"]).read_text(encoding="utf-8"))
    if config.get("split") != "train":
        raise SystemExit(f"Phase3w seed {seed} metrics are not held-out train validation")
    if Path(config.get("weights", "")).resolve() != Path(record["weights_path"]).resolve():
        raise SystemExit(f"Phase3w seed {seed} metrics use different weights")

canonical = provenance["42"]
print(canonical["metrics_path"], canonical["weights_path"], sep="\t")
PY
)
if [[ "${#canonical_spec[@]}" -ne 1 ]]; then
  echo "Expected exactly one audited seed-42 Phase3w candidate." >&2
  exit 1
fi
IFS=$'\t' read -r CANDIDATE_METRICS CANDIDATE_WEIGHTS <<< "${canonical_spec[0]}"

sha256sum "${MULTISEED_REPORT}" "${CORE_MANIFEST}" "${ROBUSTNESS_RUNNER}" \
  "${CANDIDATE_METRICS}" "${CANDIDATE_WEIGHTS}" "${BASH_SOURCE[0]}" \
  > "${INPUT_PROVENANCE}"
printf 'running pid=%s candidate_weights=%s\n' "$$" "${CANDIDATE_WEIGHTS}" > "${STATUS_FILE}"

set +e
bash "${ROBUSTNESS_RUNNER}" "${LABEL}" "${CANDIDATE_WEIGHTS}" "${CANDIDATE_METRICS}"
runner_status=$?
set -e
if [[ "${runner_status}" -eq 0 ]]; then
  FINAL_STATE="complete_candidate"
elif [[ "${runner_status}" -eq 2 ]]; then
  FINAL_STATE="complete_no_candidate"
else
  exit "${runner_status}"
fi
printf '%s runner_status=%s report=reports/phase3t_%s_empirical_pose_robustness.json\n' \
  "${FINAL_STATE}" "${runner_status}" "${LABEL}" > "${STATUS_FILE}"
echo "PHASE3T_FROM_PHASE3W_COMPLETE runner_status=${runner_status}"
exit "${runner_status}"
