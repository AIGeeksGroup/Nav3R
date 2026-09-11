#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
STATUS_DIR="${RUNTIME_ROOT}/status"
LOCK_DIR="${STATUS_DIR}/validation_scene_screen_guard.lock"
RESULT="${PTV3_VALIDATION_SCREEN_STATUS:-${STATUS_DIR}/validation_scene_screen.json}"

mkdir -p "${STATUS_DIR}" "${RUNTIME_ROOT}/logs"
if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "validation_screen_guard_already_running"
  exit 0
fi
trap 'rmdir "${LOCK_DIR}" 2>/dev/null || true' EXIT
echo "$$" > "${STATUS_DIR}/validation_scene_screen_guard.pid"

if [[ -s "${RESULT}" ]] && grep -q '"status": "complete"' "${RESULT}"; then
  echo "validation_screen_already_complete"
  exit 0
fi

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null || true)"
  memory="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  utilization="$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -n1 | tr -d ' ')"
  [[ -z "${processes}" && "${memory}" -lt 1536 && "${utilization}" -lt 5 ]]
}

for _ in $(seq 1 720); do
  if gpu_idle_once; then
    sleep 8
    if gpu_idle_once; then
      cd "${PROJECT_ROOT}"
      bash scripts/screen_ptv3_validation_scenes_l40s.sh
      echo "validation_screen_complete"
      exit 0
    fi
  fi
  sleep 60
done

echo "gpu_not_idle_before_validation_screen_timeout"
exit 2
