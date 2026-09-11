#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON_BIN="${PYTHON_BIN:-/home/ubuntu/miniconda3/envs/infinisplat/bin/python}"
SOURCE_ROOT="${HM3D_SOURCE_ROOT:-${PROJECT_ROOT}/runtime/habitat/data/hm3d_hf/Believe0029_HM3D}"
SCENE_ROOT="${HM3D_SCENE_ROOT:-${PROJECT_ROOT}/runtime/habitat/data/scene_datasets/hm3d/val}"
DATASET_ROOT="${HM3D_EPISODE_ROOT:-${PROJECT_ROOT}/runtime/habitat/data/datasets}"
STATUS_ROOT="${PROJECT_ROOT}/runtime/habitat/status"
LOCK_PATH="${STATUS_ROOT}/hm3d_extract.lock"
PID_PATH="${STATUS_ROOT}/hm3d_extract.pid"
STATUS_PATH="${STATUS_ROOT}/hm3d_extract.json"
MANIFEST_PATH="${STATUS_ROOT}/hm3d_extract_manifest.json"
COMPLETE_MARKER="${STATUS_ROOT}/.hm3d_extract_complete"
SCENE_ARCHIVE="${SOURCE_ROOT}/hm3d-val-habitat-v0.2.tar"
EPISODE_ARCHIVE="${SOURCE_ROOT}/objectnav_hm3d_v2.zip"

mkdir -p "${STATUS_ROOT}" "${SCENE_ROOT}" "${DATASET_ROOT}"
exec 9>"${LOCK_PATH}"
if ! flock -n 9; then
  printf 'HM3D extraction lock is already held: %s\n' "${LOCK_PATH}" >&2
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
    "${SOURCE_ROOT}" "${SCENE_ROOT}" "${DATASET_ROOT}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path, state, message, source_root, scene_root, dataset_root = sys.argv[1:]
payload = {
    "schema": "nav3r-hm3d-extract/v1",
    "status": state,
    "message": message,
    "source_root": source_root,
    "scene_root": scene_root,
    "dataset_root": dataset_root,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = Path(path + ".tmp")
temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, path)
PY
}

fail() {
  local exit_code=$?
  write_status "failed" "HM3D extraction or validation failed with exit code ${exit_code}"
  exit "${exit_code}"
}
trap fail ERR

if [[ -f "${COMPLETE_MARKER}" ]]; then
  write_status "complete" "existing verified extraction retained"
  exit 0
fi

[[ -s "${SCENE_ARCHIVE}" ]]
[[ -s "${EPISODE_ARCHIVE}" ]]

write_status "auditing" "checking archive members before extraction"
"${PYTHON_BIN}" - "${SCENE_ARCHIVE}" "${EPISODE_ARCHIVE}" <<'PY'
import sys
import tarfile
import zipfile
from pathlib import PurePosixPath

def safe(name: str) -> bool:
    path = PurePosixPath(name)
    return not path.is_absolute() and ".." not in path.parts

tar_path, zip_path = sys.argv[1:]
with tarfile.open(tar_path, "r:") as archive:
    bad = [member.name for member in archive.getmembers() if not safe(member.name)]
    if bad:
        raise RuntimeError(f"unsafe tar members: {bad[:5]}")
with zipfile.ZipFile(zip_path) as archive:
    bad = [member.filename for member in archive.infolist() if not safe(member.filename)]
    if bad:
        raise RuntimeError(f"unsafe zip members: {bad[:5]}")
PY

write_status "extracting_scenes" "extracting HM3D validation GLB and navmesh files"
tar -xf "${SCENE_ARCHIVE}" -C "${SCENE_ROOT}"

write_status "extracting_episodes" "extracting ObjectNav HM3D v2 episodes"
"${PYTHON_BIN}" -m zipfile -e "${EPISODE_ARCHIVE}" "${DATASET_ROOT}"

write_status "verifying" "validating extracted scene and episode inventory"
"${PYTHON_BIN}" - "${MANIFEST_PATH}" "${SCENE_ROOT}" "${DATASET_ROOT}" <<'PY'
import gzip
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

manifest_path, scene_root_raw, dataset_root_raw = sys.argv[1:]
scene_root = Path(scene_root_raw)
dataset_root = Path(dataset_root_raw)
episode_root = dataset_root / "objectnav_hm3d_v2"
glbs = sorted(scene_root.glob("*/*.basis.glb"))
navmeshes = sorted(scene_root.glob("*/*.basis.navmesh"))
val_files = sorted((episode_root / "val" / "content").glob("*.json.gz"))
if not glbs or len(glbs) != len(navmeshes):
    raise RuntimeError(
        f"invalid scene inventory: glb={len(glbs)} navmesh={len(navmeshes)}"
    )
if not val_files:
    raise RuntimeError("ObjectNav validation content is missing")

episode_counts = {}
for path in val_files:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    episode_counts[path.stem.replace(".json", "")] = len(payload.get("episodes", []))
if not any(episode_counts.values()):
    raise RuntimeError("ObjectNav validation episodes are empty")

identity = hashlib.sha256()
for path in glbs + navmeshes + val_files:
    identity.update(str(path.relative_to(path.parents[2] if path in val_files else scene_root)).encode())
    identity.update(str(path.stat().st_size).encode())

payload = {
    "schema": "nav3r-hm3d-extract-manifest/v1",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "scene_root": str(scene_root.resolve()),
    "episode_root": str(episode_root.resolve()),
    "scene_count": len(glbs),
    "glb_count": len(glbs),
    "navmesh_count": len(navmeshes),
    "validation_scene_count": len(val_files),
    "validation_episode_count": sum(episode_counts.values()),
    "validation_episode_counts_by_scene": episode_counts,
    "inventory_sha256": identity.hexdigest(),
}
temporary = Path(manifest_path + ".tmp")
temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
os.replace(temporary, manifest_path)
PY

printf '%s\n' "source=${SOURCE_ROOT}" >"${COMPLETE_MARKER}"
write_status "complete" "HM3D validation scenes and ObjectNav episodes are ready"
