#!/usr/bin/env bash
set -euo pipefail

SOURCE_HOST="${NAV3R_SOURCE_HOST:-60.171.65.125}"
SOURCE_PORT="${NAV3R_SOURCE_PORT:-30116}"
SOURCE_USER="${NAV3R_SOURCE_USER:-root}"
SOURCE_ROOT="${NAV3R_SOURCE_ROOT:-/root/userdata/Nav3R}"
SOURCE_KEY="${NAV3R_SOURCE_KEY:-${HOME}/.ssh/nav3r_migration_ed25519}"
PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
RUNTIME_ROOT="${PROJECT_ROOT}/runtime/ptv3"
ARCHIVE="${RUNTIME_ROOT}/conda_env_nav3r0805.tar.gz"
# Ceph is appropriate for project data and checkpoints but is pathologically
# slow for the tens of thousands of tiny files in a Conda prefix. Keep the
# project-visible path as a symlink while placing the 7.4GB runtime on the
# node-local disk. This uses only a small fraction of the available local
# space and leaves all experiment inputs/outputs under PROJECT_ROOT.
ENV_STORAGE_ROOT="${NAV3R_ENV_STORAGE_ROOT:-${HOME}/.cache/nav3r0805_runtime}"
ENV_ROOT="${ENV_STORAGE_ROOT}/conda_env"
ENV_LINK="${RUNTIME_ROOT}/conda_env"
STATE="${PROJECT_ROOT}/.codex_automation_state.json"
SSH_TRANSPORT="ssh -i ${SOURCE_KEY} -p ${SOURCE_PORT} -o BatchMode=yes -o StrictHostKeyChecking=no"
REUSE_EXISTING_ENV="${NAV3R_REUSE_EXISTING_ENV:-0}"

update_state() {
  local stage="$1"
  python3 - "${STATE}" "${stage}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
path = Path(sys.argv[1])
payload = json.loads(path.read_text()) if path.exists() else {}
payload.update({
    "stage": sys.argv[2],
    "environment_setup_pid": os.getppid(),
    "updated_at": datetime.now(timezone.utc).isoformat(),
})
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
PY
}

mkdir -p "${RUNTIME_ROOT}"
if [[ "${REUSE_EXISTING_ENV}" != "1" ]]; then
  update_state "pulling_environment_archive"
  rsync -a --partial --info=stats2 -e "${SSH_TRANSPORT}" \
    "${SOURCE_USER}@${SOURCE_HOST}:${SOURCE_ROOT}/runtime/ptv3/conda_env_nav3r0805.tar.gz" \
    "${ARCHIVE}"

  update_state "extracting_environment"
  mkdir -p "${ENV_ROOT}"
  tar -xzf "${ARCHIVE}" -C "${ENV_ROOT}"
  "${ENV_ROOT}/bin/python" "${ENV_ROOT}/bin/conda-unpack"
else
  [[ -x "${ENV_ROOT}/bin/python" ]] || { echo "existing_environment_missing"; exit 5; }
fi
if [[ -e "${ENV_LINK}" && ! -L "${ENV_LINK}" ]]; then
  echo "environment_link_path_is_existing_directory:${ENV_LINK}"
  exit 4
fi
ln -sfn "${ENV_ROOT}" "${ENV_LINK}"

# The trainer prepends this migrated source tree to sys.path. Avoid a legacy
# editable install, whose setup.py now conflicts with modern setuptools.
export PYTHONPATH="${RUNTIME_ROOT}/sonata:${PYTHONPATH:-}"

update_state "verifying_environment"
"${ENV_ROOT}/bin/python" - <<'PY'
import json
import torch
import transformers
import spconv.pytorch as spconv
import sonata

assert torch.cuda.is_available()
print(json.dumps({
    "torch": torch.__version__,
    "transformers": transformers.__version__,
    "cuda": torch.version.cuda,
    "gpu": torch.cuda.get_device_name(0),
    "spconv": spconv.__name__,
    "sonata": sonata.__name__,
}))
PY

update_state "environment_ready"
echo "h800_environment_ready"
