#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
HABITAT_PYTHON="${HABITAT_PYTHON:-/home/ubuntu/miniconda3/envs/nav3r-habitat/bin/python}"
PHYSICAL_GPU_INDEX="${NAV3R_HABITAT_SIM_GPU:-3}"
RUN_TAG="${NAV3R_HABITAT_RUN_TAG:-v3}"
PLAN_TAG="${NAV3R_HABITAT_PLAN_TAG:-v3}"
STATUS_ROOT="${PROJECT_ROOT}/runtime/habitat/status"
PLAN_ROOT="${PROJECT_ROOT}/runtime/habitat/navigation_${PLAN_TAG}"
NAV_ROOT="${PROJECT_ROOT}/runtime/habitat/navigation_${RUN_TAG}"
PLAN="${PLAN_ROOT}/policy_plan.json"
OUTPUT_ROOT="${NAV_ROOT}/formal"
RESULT="${OUTPUT_ROOT}/result.json"
SMOKE_RESULT="${NAV_ROOT}/render_smoke.json"
LOCK="${STATUS_ROOT}/habitat_logged_navigation_${RUN_TAG}.lock"
PID_FILE="${STATUS_ROOT}/habitat_logged_navigation_${RUN_TAG}.pid"
STATUS="${STATUS_ROOT}/habitat_logged_navigation_${RUN_TAG}.json"
LOG="${STATUS_ROOT}/habitat_logged_navigation_${RUN_TAG}.log"
RESERVATION="${STATUS_ROOT}/habitat_logged_navigation_${RUN_TAG}_gpu_reservation.json"

mkdir -p "${STATUS_ROOT}" "${NAV_ROOT}" "${OUTPUT_ROOT}"
exec 9>"${LOCK}"
if ! flock -n 9; then
  printf 'Habitat navigation lock is already held: %s\n' "${LOCK}" >&2
  exit 73
fi
printf '%s\n' "$$" >"${PID_FILE}"

write_status() {
  local state="$1" message="$2"
  /home/ubuntu/miniconda3/bin/python - "${STATUS}" "${state}" "${message}" \
    "${PLAN}" "${RESULT}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path, state, message, plan, result = sys.argv[1:]
payload = {
    "schema": "nav3r-habitat-logged-navigation-guard/v1",
    "status": state,
    "message": message,
    "plan": plan,
    "result": result,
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
  write_status "failed" "Habitat navigation failed with exit code ${exit_code}"
  exit "${exit_code}"
}
trap fail ERR

if [[ -s "${RESULT}" ]]; then
  state="$(${HABITAT_PYTHON} - "${RESULT}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
assert payload["schema"] == "nav3r-habitat-logged-navigation-result/v1"
print(payload["status"])
PY
)"
  write_status "${state}" "existing Habitat result retained"
  exit 0
fi

write_status "waiting_for_prerequisites" "waiting for Habitat-Sim and frozen policy plan"
for _ in $(seq 1 720); do
  setup_ready="$(/home/ubuntu/miniconda3/bin/python - "${STATUS_ROOT}/habitat_setup.json" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
print(int(path.is_file() and json.load(path.open()).get("status") == "complete"))
PY
)"
  plan_ready="$(/home/ubuntu/miniconda3/bin/python - "${PLAN}" <<'PY'
import json
import sys
from pathlib import Path
path = Path(sys.argv[1])
print(int(path.is_file() and json.load(path.open()).get("status") == "complete"))
PY
)"
  if [[ "${setup_ready}" == "1" && "${plan_ready}" == "1" ]]; then
    break
  fi
  sleep 60
done
[[ -x "${HABITAT_PYTHON}" && -s "${PLAN}" ]] || {
  printf 'Habitat prerequisites did not become ready\n' >&2
  exit 4
}
"${HABITAT_PYTHON}" -c 'import habitat_sim, imageio, imageio_ffmpeg, pandas'

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi -i "${PHYSICAL_GPU_INDEX}" --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi -i "${PHYSICAL_GPU_INDEX}" --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi -i "${PHYSICAL_GPU_INDEX}" --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

write_status "waiting_for_gpu" "waiting for an uncontended Habitat render GPU"
for _ in $(seq 1 720); do
  if gpu_idle_once; then
    sleep 31
    if gpu_idle_once; then
      break
    fi
  fi
  sleep 60
done
gpu_idle_once || { printf 'GPU %s did not become idle\n' "${PHYSICAL_GPU_INDEX}" >&2; exit 6; }

/home/ubuntu/miniconda3/bin/python - "${RESERVATION}" "${PHYSICAL_GPU_INDEX}" "$$" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

Path(sys.argv[1]).write_text(json.dumps({
    "gpu": int(sys.argv[2]),
    "launcher_pid": int(sys.argv[3]),
    "purpose": "Habitat-Sim RGB rendering and logged-candidate navigation",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n", encoding="utf-8")
PY

export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU_INDEX}"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
cd "${PROJECT_ROOT}"
write_status "smoke" "running Habitat-Sim EGL render and action smoke"
"${HABITAT_PYTHON}" scripts/smoke_habitat_render_l40s.py \
  --scene runtime/habitat/data/scene_datasets/hm3d/val/00802-wcojb4TFT35/wcojb4TFT35.basis.glb \
  --gpu-index 0 \
  --output-json "${SMOKE_RESULT}" >>"${LOG}" 2>&1

"${HABITAT_PYTHON}" - "${SMOKE_RESULT}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
assert payload["status"] == "complete"
assert payload["frames_differ"] is True
assert payload["sensor_shape"][:2] == [256, 256]
PY

write_status "evaluating" "running paired Habitat-Sim episodes and saving videos"
"${HABITAT_PYTHON}" scripts/run_habitat_logged_navigation.py \
  --plan "${PLAN}" \
  --output-root "${OUTPUT_ROOT}" \
  --gpu-index 0 \
  --max-steps 500 \
  --success-distance 0.25 \
  --video-stride 2 >>"${LOG}" 2>&1

final_state="$(${HABITAT_PYTHON} - "${RESULT}" <<'PY'
import json
import sys
payload = json.load(open(sys.argv[1]))
assert payload["schema"] == "nav3r-habitat-logged-navigation-result/v1"
assert payload["artifacts"]["video_count"] == 250
assert payload["acceptance_checks"]["videos_complete"] is True
assert payload["acceptance_checks"]["paired_episode_count"] is True
print(payload["status"])
PY
)"
write_status "${final_state}" "Habitat metrics and all episode videos are complete"
