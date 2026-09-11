#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_ROOT="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}"
PYTHON="${ENV_ROOT}/bin/python"
SOURCE_ROOT="${CORRECTNAV_HABITAT_LAB_ROOT:-${ROOT}/runtime/correctnav/dependencies/habitat-lab}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
STATUS="${STATUS_ROOT}/correctnav_habitat_lab_setup.json"
LOCK="${STATUS_ROOT}/correctnav_habitat_lab_setup.lock"
LOG="${STATUS_ROOT}/correctnav_habitat_lab_setup.log"
REVISION="${CORRECTNAV_HABITAT_LAB_REVISION:-v0.3.3}"

mkdir -p "${STATUS_ROOT}" "$(dirname "${SOURCE_ROOT}")"
exec 9>"${LOCK}"
if ! flock -n 9; then
  echo "Habitat-Lab setup lock is already held" >&2
  exit 3
fi

status() {
  local state="$1"
  local stage="$2"
  local message="$3"
  "${PYTHON}" - "${STATUS}" "${state}" "${stage}" "${message}" "${SOURCE_ROOT}" "${REVISION}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path

path, state, stage, message, source, revision = sys.argv[1:]
payload = {
    "schema": "nav3r-correctnav-habitat-lab-setup/v1",
    "status": state,
    "stage": stage,
    "message": message,
    "source_root": source,
    "requested_revision": revision,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
target = Path(path)
target.parent.mkdir(parents=True, exist_ok=True)
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}

exec > >(tee -a "${LOG}") 2>&1
trap 'status failed setup "Habitat-Lab setup failed; inspect log"' ERR

if [[ ! -x "${PYTHON}" ]]; then
  echo "Missing Python: ${PYTHON}" >&2
  exit 2
fi
status running clone "fetching official Habitat-Lab source"
if [[ ! -d "${SOURCE_ROOT}/.git" ]]; then
  git clone --filter=blob:none --branch "${REVISION}" --single-branch \
    https://github.com/facebookresearch/habitat-lab.git "${SOURCE_ROOT}"
fi
git -C "${SOURCE_ROOT}" fetch --tags origin "${REVISION}"
git -C "${SOURCE_ROOT}" checkout --detach "${REVISION}"

status running install "installing habitat-lab and habitat-baselines into the isolated environment"
"${PYTHON}" -m pip install --no-input -e "${SOURCE_ROOT}/habitat-lab"
"${PYTHON}" -m pip install --no-input -e "${SOURCE_ROOT}/habitat-baselines"

status running verify "verifying Habitat R2R and DD-PPO imports"
"${PYTHON}" - "${SOURCE_ROOT}" "${STATUS}" <<'PY'
import hashlib
import json
import os
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

source = Path(sys.argv[1])
status_path = Path(sys.argv[2])
import habitat
import habitat_sim
from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
from habitat_baselines.rl.ddppo.policy import resnet_policy

config = source / "habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml"
if not config.is_file():
    raise FileNotFoundError(config)
commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
payload = {
    "schema": "nav3r-correctnav-habitat-lab-setup/v1",
    "status": "complete",
    "stage": "verified",
    "message": "Habitat-Lab/Baselines R2R environment is ready",
    "source_root": str(source),
    "commit": commit,
    "habitat_module": habitat.__file__,
    "habitat_sim_version": getattr(habitat_sim, "__version__", "unknown"),
    "r2r_config": str(config),
    "shortest_path_follower": ShortestPathFollower.__module__,
    "ddppo_resnet_policy": resnet_policy.__file__,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = status_path.with_suffix(status_path.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, status_path)
print(json.dumps(payload, indent=2))
PY
