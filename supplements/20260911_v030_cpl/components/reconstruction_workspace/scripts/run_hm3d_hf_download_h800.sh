#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
REPO_ID="${HM3D_REPO_ID:-Believe0029/HM3D}"
REVISION="${HM3D_REVISION:-7722dfd94b02c3a83c08803e5066c3e31f173493}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE:-1}"
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT:-600}"
HF_BIN="${HF_BIN:-/home/ubuntu/miniconda3/envs/infinisplat/bin/hf}"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/infinisplat/bin/python}"
DATA_ROOT="${HM3D_DATA_ROOT:-${PROJECT_ROOT}/runtime/habitat/data/hm3d_hf/Believe0029_HM3D}"
STATUS_ROOT="${PROJECT_ROOT}/runtime/habitat/status"
LOCK_PATH="${STATUS_ROOT}/hm3d_hf_download.lock"
PID_PATH="${STATUS_ROOT}/hm3d_hf_download.pid"
STATUS_PATH="${STATUS_ROOT}/hm3d_hf_download.json"
MANIFEST_PATH="${STATUS_ROOT}/hm3d_hf_manifest.json"
COMPLETE_MARKER="${DATA_ROOT}/.hm3d_hf_download_complete"

mkdir -p "${DATA_ROOT}" "${STATUS_ROOT}"
exec 9>"${LOCK_PATH}"
if ! flock -n 9; then
  printf 'HM3D download lock is already held: %s\n' "${LOCK_PATH}" >&2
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
  "${PYTHON_BIN}" - "${STATUS_PATH}" "${state}" "${message}" \
    "${REPO_ID}" "${REVISION}" "${HF_ENDPOINT}" "${DATA_ROOT}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path, state, message, repo_id, revision, endpoint, data_root = sys.argv[1:]
payload = {
    "schema": "nav3r-hm3d-hf-download/v1",
    "status": state,
    "message": message,
    "repo_id": repo_id,
    "revision": revision,
    "endpoint": endpoint,
    "data_root": data_root,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = Path(path + ".tmp")
temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
}

fail() {
  local exit_code=$?
  write_status "failed" "hf download or verification failed with exit code ${exit_code}"
  exit "${exit_code}"
}
trap fail ERR

if [[ -f "${COMPLETE_MARKER}" ]]; then
  write_status "complete" "existing verified download retained"
  exit 0
fi

write_status "downloading" "downloading pinned HM3D dataset revision"
HF_ENDPOINT="${HF_ENDPOINT}" \
HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE}" \
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT}" \
"${HF_BIN}" download "${REPO_ID}" \
  --repo-type dataset \
  --revision "${REVISION}" \
  --local-dir "${DATA_ROOT}" \
  --max-workers 4

write_status "verifying" "verifying downloaded files against Hub metadata"
HF_ENDPOINT="${HF_ENDPOINT}" \
HF_XET_HIGH_PERFORMANCE="${HF_XET_HIGH_PERFORMANCE}" \
HF_HUB_DOWNLOAD_TIMEOUT="${HF_HUB_DOWNLOAD_TIMEOUT}" \
"${HF_BIN}" cache verify "${REPO_ID}" \
  --type dataset \
  --revision "${REVISION}" \
  --local-dir "${DATA_ROOT}" \
  --fail-on-missing-files

"${PYTHON_BIN}" - "${MANIFEST_PATH}" "${REPO_ID}" "${REVISION}" \
  "${HF_ENDPOINT}" "${DATA_ROOT}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

manifest_path, repo_id, revision, endpoint, data_root = sys.argv[1:]
root = Path(data_root)
files = []
for path in sorted(root.iterdir()):
    if path.is_file() and not path.name.startswith("."):
        files.append({"name": path.name, "size_bytes": path.stat().st_size})
payload = {
    "schema": "nav3r-hm3d-hf-manifest/v1",
    "repo_id": repo_id,
    "revision": revision,
    "endpoint": endpoint,
    "data_root": str(root.resolve()),
    "verified_with_hf_cache_verify": True,
    "created_at": datetime.now(timezone.utc).isoformat(),
    "files": files,
    "total_size_bytes": sum(item["size_bytes"] for item in files),
}
temporary = Path(manifest_path + ".tmp")
temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, manifest_path)
PY

printf '%s\n' "repo_id=${REPO_ID}" "revision=${REVISION}" >"${COMPLETE_MARKER}"
write_status "complete" "download and Hub verification completed"
