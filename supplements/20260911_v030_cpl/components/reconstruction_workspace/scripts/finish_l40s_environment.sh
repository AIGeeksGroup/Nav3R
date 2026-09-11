#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/root/userdata/Nav3R}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime"

wait_for_pidfile() {
  local pidfile="$1"
  local label="$2"
  if [[ ! -f "${pidfile}" ]]; then
    return
  fi
  local pid
  pid="$(cat "${pidfile}")"
  while kill -0 "${pid}" 2>/dev/null; do
    printf 'Waiting for %s (PID %s)...\n' "${label}" "${pid}"
    sleep 30
  done
}

wait_for_pidfile \
  "${RUNTIME_ROOT}/setup_correctnav_inference_l40s.pid" \
  "CorrectNav dependencies"

"${PROJECT_ROOT}/scripts/setup_correctnav_inference_l40s.sh"
"${PROJECT_ROOT}/scripts/setup_habitat_l40s.sh"
"${PROJECT_ROOT}/scripts/setup_zplusm_inference_l40s.sh"

printf 'l40s_environment_complete\n'
