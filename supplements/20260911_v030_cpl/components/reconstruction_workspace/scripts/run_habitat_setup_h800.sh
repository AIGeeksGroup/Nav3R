#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME_ROOT="${RUNTIME_ROOT:-${PROJECT_ROOT}/runtime}"
CONDA_ROOT="${CONDA_ROOT:-/home/ubuntu/miniconda3}"
ENV_ROOT="${HABITAT_ENV_ROOT:-${CONDA_ROOT}/envs/nav3r-habitat}"
STATUS_ROOT="${PROJECT_ROOT}/runtime/habitat/status"
LOCK_PATH="${STATUS_ROOT}/habitat_setup.lock"
PID_PATH="${STATUS_ROOT}/habitat_setup.pid"
STATUS_PATH="${STATUS_ROOT}/habitat_setup.json"
PYTHON_BOOTSTRAP="${CONDA_ROOT}/bin/python"

mkdir -p "${STATUS_ROOT}"
exec 9>"${LOCK_PATH}"
if ! flock -n 9; then
  printf 'Habitat setup lock is already held: %s\n' "${LOCK_PATH}" >&2
  exit 73
fi

printf '%s\n' "$$" >"${PID_PATH}"
cleanup() {
  rm -f "${PID_PATH}"
}
trap cleanup EXIT

write_status() {
  local state="$1"
  local message="$2"
  "${PYTHON_BOOTSTRAP}" - "${STATUS_PATH}" "${state}" "${message}" "${ENV_ROOT}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path, state, message, env_root = sys.argv[1:]
payload = {
    "schema": "nav3r-habitat-setup/v1",
    "status": state,
    "message": message,
    "env_root": env_root,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = Path(path + ".tmp")
temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
}

fail() {
  local exit_code=$?
  write_status "failed" "Habitat environment setup failed with exit code ${exit_code}"
  exit "${exit_code}"
}
trap fail ERR

if [[ -x "${ENV_ROOT}/bin/python" ]] && \
  "${ENV_ROOT}/bin/python" -c 'import habitat_sim' >/dev/null 2>&1; then
  write_status "complete" "existing Habitat-Sim environment retained"
  exit 0
fi

write_status "installing" "creating isolated official Habitat-Sim 0.3.3 environment"
PROJECT_ROOT="${PROJECT_ROOT}" \
RUNTIME_ROOT="${RUNTIME_ROOT}" \
CONDA_ROOT="${CONDA_ROOT}" \
ENV_ROOT="${ENV_ROOT}" \
HABITAT_LAB_SOURCE="${RUNTIME_ROOT}/sources/habitat-lab-unavailable" \
CONDA_PKGS_DIRS="${CONDA_PKGS_DIRS:-${HOME}/.cache/nav3r/conda_pkgs}" \
CONDA_VERIFY_THREADS="${CONDA_VERIFY_THREADS:-1}" \
CONDA_EXECUTE_THREADS="${CONDA_EXECUTE_THREADS:-1}" \
bash "${PROJECT_ROOT}/scripts/setup_habitat_l40s.sh"

"${ENV_ROOT}/bin/python" -m pip install \
  "imageio>=2.34,<3" \
  "imageio-ffmpeg>=0.5,<1" \
  "pandas>=2.0,<3" \
  "pyyaml>=6,<7"

"${ENV_ROOT}/bin/python" -c \
  'import habitat_sim, imageio, imageio_ffmpeg, pandas; print(habitat_sim.__version__)'
write_status "complete" "Habitat-Sim 0.3.3 and video dependencies are ready"
