#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_ASSET_PYTHON:-/home/ubuntu/miniconda3/envs/diffsynth/bin/python}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
OUTPUT="${ROOT}/runtime/correctnav/checkpoints/siglip-so400m-patch14-384"
STATUS="${STATUS_ROOT}/correctnav_siglip_download.json"
MANIFEST="${STATUS_ROOT}/correctnav_siglip_manifest.json"
LOCK="${STATUS_ROOT}/correctnav_siglip_download.lock"
LOG="${STATUS_ROOT}/correctnav_siglip_download.log"

mkdir -p "${STATUS_ROOT}" "${OUTPUT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "SigLIP download is already running" >&2; exit 3; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-siglip-status/v1",
    "status": sys.argv[2],
    "message": sys.argv[3],
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'status failed "SigLIP download or checksum verification failed"' ERR
status running "pinning and downloading the CorrectNav SigLIP vision tower"
"${PYTHON}" "${ROOT}/scripts/download_correctnav_siglip_remote.py" \
  --repo-id google/siglip-so400m-patch14-384 \
  --revision main \
  --output "${OUTPUT}" \
  --manifest "${MANIFEST}"
status complete "CorrectNav SigLIP vision tower is pinned and verified"
