#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${PTV3_PYTHON:-${PROJECT_ROOT}/runtime/ptv3/conda_env/bin/python}"
GPU_INDEX="${NAV3R_HABITAT_PLAN_GPU:-2}"
EPISODES_PER_SCENE="${NAV3R_HABITAT_EPISODES_PER_SCENE:-10}"
RUN_TAG="${NAV3R_HABITAT_PLAN_TAG:-v3}"
ENSEMBLE_RULE="${NAV3R_HABITAT_ENSEMBLE_RULE:-mean_logits}"
EXCLUDE_PLAN="${NAV3R_HABITAT_EXCLUDE_PLAN:-}"
USE_ALL_REMAINING="${NAV3R_HABITAT_USE_ALL_REMAINING:-0}"
EXPECTED_SAMPLE_COUNT="${NAV3R_HABITAT_EXPECTED_SAMPLE_COUNT:-50}"
STATUS_ROOT="${PROJECT_ROOT}/runtime/habitat/status"
OUTPUT_ROOT="${PROJECT_ROOT}/runtime/habitat/navigation_${RUN_TAG}"
OUTPUT="${OUTPUT_ROOT}/policy_plan.json"
LOCK="${STATUS_ROOT}/habitat_logged_plan_${RUN_TAG}.lock"
PID_FILE="${STATUS_ROOT}/habitat_logged_plan_${RUN_TAG}.pid"
STATUS="${STATUS_ROOT}/habitat_logged_plan_${RUN_TAG}.json"
LOG="${STATUS_ROOT}/habitat_logged_plan_${RUN_TAG}.log"
RESERVATION="${STATUS_ROOT}/habitat_logged_plan_${RUN_TAG}_gpu_reservation.json"

mkdir -p "${STATUS_ROOT}" "${OUTPUT_ROOT}"
exec 9>"${LOCK}"
if ! flock -n 9; then
  printf 'Habitat planning lock is already held: %s\n' "${LOCK}" >&2
  exit 73
fi
printf '%s\n' "$$" >"${PID_FILE}"

write_status() {
  local state="$1" message="$2"
  "${PYTHON}" - "${STATUS}" "${state}" "${message}" "${OUTPUT}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path, state, message, output = sys.argv[1:]
payload = {
    "schema": "nav3r-habitat-logged-plan-guard/v1",
    "status": state,
    "message": message,
    "output": output,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = Path(path + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
}

cleanup() {
  rm -f "${PID_FILE}" "${RESERVATION}"
}
trap cleanup EXIT
fail() {
  local exit_code=$?
  write_status "failed" "policy planning failed with exit code ${exit_code}"
  exit "${exit_code}"
}
trap fail ERR

if [[ -s "${OUTPUT}" ]]; then
  "${PYTHON}" - "${OUTPUT}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
assert payload["schema"] == "nav3r-habitat-logged-candidate-plan/v1"
assert payload["status"] == "complete"
PY
  write_status "complete" "existing validated policy plan retained"
  exit 0
fi

"${PYTHON}" - "${PROJECT_ROOT}/runtime/habitat/status/hm3d_extract.json" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
assert payload["status"] == "complete"
PY

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi -i "${GPU_INDEX}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${GPU_INDEX}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

write_status "waiting_for_gpu" "waiting for an uncontended GPU"
for _ in $(seq 1 720); do
  if gpu_idle_once; then
    sleep 31
    if gpu_idle_once; then
      break
    fi
  fi
  sleep 60
done
gpu_idle_once || { printf 'GPU %s did not become idle\n' "${GPU_INDEX}" >&2; exit 6; }

"${PYTHON}" - "${RESERVATION}" "${GPU_INDEX}" "$$" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "gpu": int(sys.argv[2]),
    "launcher_pid": int(sys.argv[3]),
    "purpose": "frozen_ptv3_habitat_policy_planning",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n", encoding="utf-8")
PY

write_status "planning" "running frozen baseline and three Nav3R adapters"
export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
export PATH="${PROJECT_ROOT}/runtime/ptv3/conda_env/bin:${PATH}"
export LD_LIBRARY_PATH="${PROJECT_ROOT}/runtime/ptv3/conda_env/lib:${LD_LIBRARY_PATH:-}"
export HF_HOME="${PROJECT_ROOT}/runtime/ptv3/hf_home"
export TORCH_HOME="${PROJECT_ROOT}/runtime/ptv3/torch_home"
cd "${PROJECT_ROOT}"
planner_args=(
  --project-root "${PROJECT_ROOT}"
  --gpu-index "${GPU_INDEX}"
  --episodes-per-scene "${EPISODES_PER_SCENE}"
  --ensemble-rule "${ENSEMBLE_RULE}"
  --output "${OUTPUT}"
)
if [[ -n "${EXCLUDE_PLAN}" ]]; then
  planner_args+=(--exclude-plan "${EXCLUDE_PLAN}")
fi
if [[ "${USE_ALL_REMAINING}" == "1" ]]; then
  planner_args+=(--use-all-remaining)
fi
"${PYTHON}" scripts/plan_ptv3_habitat_logged_navigation.py \
  "${planner_args[@]}" >"${LOG}" 2>&1

"${PYTHON}" - "${OUTPUT}" "${EXPECTED_SAMPLE_COUNT}" "${ENSEMBLE_RULE}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
assert payload["status"] == "complete"
assert payload["sample_count"] == int(sys.argv[2])
assert payload["ensemble_rule"] == sys.argv[3]
assert payload["policies"] == ["baseline", "seed42", "seed123", "seed777", "ensemble"]
assert payload["freshness"]["fresh_decision_identity_count"] == payload["sample_count"]
PY
write_status "complete" "frozen policy plan is ready for Habitat-Sim"
