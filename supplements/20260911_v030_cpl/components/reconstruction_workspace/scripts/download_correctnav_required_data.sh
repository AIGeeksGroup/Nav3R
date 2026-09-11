#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
DATA_ROOT="${CORRECTNAV_DATA_ROOT:-${ROOT}/runtime/correctnav/data/habitat-data-0.2.5}"
DOWNLOAD_ROOT="${DATA_ROOT}/downloads"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
THIRD_PARTY_ROOT="${ROOT}/third_party"

HF_BIN="${HF_BIN:-/home/ubuntu/miniconda3/envs/diffsynth/bin/hf}"
HF_PYTHON="${HF_PYTHON:-/home/ubuntu/miniconda3/envs/diffsynth/bin/python}"
GDOWN_BIN="${GDOWN_BIN:-/home/ubuntu/miniconda3/envs/vipe/bin/gdown}"
CURL_BIN="${CURL_BIN:-/usr/bin/curl}"
ARIA2_BIN="${ARIA2_BIN:-/usr/bin/aria2c}"

MP3D_REPO="Believe0029/MP3D_hab"
MP3D_REVISION="31f46e98d75a7958a8eebc6683e0093ed1403a60"
MP3D_FILENAME="mp3d_habitat.zip"
MP3D_EXPECTED_BYTES="16085306031"
MP3D_EXPECTED_SHA256="470948ee78ff4d6dc4c4870395d1e790a0f15c72065d1f62cdd229b2bcbe0d36"
R2R_FILE_ID="1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm"
VLNCE_REVISION="729d141b2ee10628061ada74dd3a5b9f70faeba5"

STATUS_JSON="${STATUS_ROOT}/correctnav_required_data.json"
LOG_PATH="${STATUS_ROOT}/correctnav_required_data.log"
MANIFEST_JSON="${STATUS_ROOT}/correctnav_required_data_manifest.json"
LOCK_DIR="${STATUS_ROOT}/correctnav_required_data.lock"

mkdir -p "${DOWNLOAD_ROOT}" "${STATUS_ROOT}" "${THIRD_PARTY_ROOT}"

if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  echo "download lock already exists: ${LOCK_DIR}" >&2
  exit 17
fi
printf '%s\n' "$$" > "${LOCK_DIR}/pid"

write_status() {
  local status="$1" stage="$2" message="$3"
  "${HF_PYTHON}" - "${STATUS_JSON}" "${status}" "${stage}" "${message}" "${DATA_ROOT}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-required-data/v1",
    "status": sys.argv[2],
    "stage": sys.argv[3],
    "message": sys.argv[4],
    "data_root": sys.argv[5],
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

cleanup_lock() {
  rm -f "${LOCK_DIR}/pid"
  rmdir "${LOCK_DIR}" 2>/dev/null || true
}

on_error() {
  local code=$?
  trap - ERR
  write_status "failed" "error" "download or verification failed with exit code ${code}"
  cleanup_lock
  exit "${code}"
}

trap on_error ERR
trap cleanup_lock EXIT

write_status "running" "preflight" "checking tools and target directories"
for executable in "${HF_BIN}" "${HF_PYTHON}" "${GDOWN_BIN}" "${CURL_BIN}" "${ARIA2_BIN}"; do
  test -x "${executable}"
done
command -v git >/dev/null

if test -f "${MANIFEST_JSON}"; then
  if "${HF_PYTHON}" - "${MANIFEST_JSON}" <<'PY'
import json, sys
p = json.load(open(sys.argv[1], encoding="utf-8"))
raise SystemExit(0 if p.get("status") == "complete" else 1)
PY
  then
    write_status "complete" "already_complete" "verified manifest already exists"
    exit 0
  fi
fi

write_status "running" "download_vlnce" "downloading pinned VLN-CE source archive"
VLNCE_ROOT="${THIRD_PARTY_ROOT}/VLN-CE"
VLNCE_ARCHIVE="${DOWNLOAD_ROOT}/VLN-CE-${VLNCE_REVISION}.tar.gz"
VLNCE_STAGE="${THIRD_PARTY_ROOT}/.VLN-CE.extracting"
if ! test -d "${VLNCE_ROOT}"; then
  rm -rf "${THIRD_PARTY_ROOT}/.VLN-CE.cloning"
  rm -rf "${VLNCE_STAGE}"
  rm -f "${VLNCE_ARCHIVE}.partial"
  "${CURL_BIN}" --fail --location \
    --connect-timeout 30 --max-time 300 \
    --retry 5 --retry-delay 5 --retry-all-errors \
    "https://codeload.github.com/jacobkrantz/VLN-CE/tar.gz/${VLNCE_REVISION}" \
    --output "${VLNCE_ARCHIVE}.partial"
  mv "${VLNCE_ARCHIVE}.partial" "${VLNCE_ARCHIVE}"
  mkdir -p "${VLNCE_STAGE}"
  "${HF_PYTHON}" - "${VLNCE_ARCHIVE}" "${VLNCE_STAGE}" "${VLNCE_ROOT}" <<'PY'
import shutil
import sys
import tarfile
from pathlib import Path

archive, stage, final = map(Path, sys.argv[1:])
with tarfile.open(archive, "r:gz") as handle:
    handle.extractall(stage)
candidates = [p for p in stage.iterdir() if p.is_dir()]
if len(candidates) != 1:
    raise RuntimeError(f"expected one VLN-CE archive root, found {len(candidates)}")
if final.exists():
    raise RuntimeError(f"refusing to overwrite existing target: {final}")
shutil.move(str(candidates[0]), str(final))
PY
fi
test -f "${VLNCE_ROOT}/README.md"
VLNCE_SHA="${VLNCE_REVISION}"

write_status "running" "download_mp3d" "downloading pinned MP3D Habitat archive"
MP3D_LOCAL_DIR="${DOWNLOAD_ROOT}/Believe0029_MP3D_hab"
mkdir -p "${MP3D_LOCAL_DIR}"
MP3D_ARCHIVE="${MP3D_LOCAL_DIR}/${MP3D_FILENAME}"
mp3d_download_complete=0
for attempt in $(seq 1 20); do
  hf_endpoint="https://hf-mirror.com"
  mp3d_url="${hf_endpoint}/datasets/${MP3D_REPO}/resolve/${MP3D_REVISION}/${MP3D_FILENAME}"
  if "${ARIA2_BIN}" \
    --continue=true \
    --auto-file-renaming=false \
    --allow-overwrite=true \
    --file-allocation=none \
    --split=4 \
    --max-connection-per-server=4 \
    --min-split-size=16M \
    --connect-timeout=20 \
    --timeout=60 \
    --max-tries=20 \
    --retry-wait=10 \
    --lowest-speed-limit=32K \
    --summary-interval=30 \
    --dir="${MP3D_LOCAL_DIR}" \
    --out="${MP3D_FILENAME}" \
    "${mp3d_url}"
  then
    mp3d_download_complete=1
    break
  fi
  delay=$((attempt * 30))
  if test "${delay}" -gt 300; then delay=300; fi
  write_status "running" "download_mp3d_retry" \
    "Hugging Face attempt ${attempt}/20 via ${hf_endpoint} failed; retrying in ${delay}s"
  sleep "${delay}"
done
test "${mp3d_download_complete}" -eq 1
test -s "${MP3D_ARCHIVE}"
test "$(stat -c %s "${MP3D_ARCHIVE}")" -eq "${MP3D_EXPECTED_BYTES}"

write_status "running" "extract_mp3d" "extracting MP3D Habitat scenes"
MP3D_FINAL="${DATA_ROOT}/scenes/mp3d"
MP3D_STAGE="${DATA_ROOT}/.extracting_mp3d"
if ! test -d "${MP3D_FINAL}"; then
  mkdir -p "${MP3D_STAGE}" "${DATA_ROOT}/scenes"
  "${HF_PYTHON}" - "${MP3D_ARCHIVE}" "${MP3D_STAGE}" <<'PY'
import sys
import zipfile
from pathlib import Path

archive, target = map(Path, sys.argv[1:])
with zipfile.ZipFile(archive) as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"corrupt zip member: {bad}")
    zf.extractall(target)
PY
  "${HF_PYTHON}" - "${MP3D_STAGE}" "${MP3D_FINAL}" <<'PY'
import shutil
import sys
from pathlib import Path

stage, final = map(Path, sys.argv[1:])
candidates = []
for directory in [stage, *stage.rglob("mp3d")]:
    scene_dirs = {p.parent for p in directory.glob("*/*.glb")}
    if len(scene_dirs) >= 80:
        candidates.append((len(scene_dirs), directory))
if not candidates:
    raise RuntimeError("could not locate extracted MP3D scene root")
candidates.sort(key=lambda item: (-item[0], len(str(item[1]))))
source = candidates[0][1]
if final.exists():
    raise RuntimeError(f"refusing to overwrite existing target: {final}")
final.parent.mkdir(parents=True, exist_ok=True)
shutil.move(str(source), str(final))
PY
fi

write_status "running" "download_r2r" "downloading R2R_VLNCE v1.3 episodes"
R2R_ARCHIVE="${DOWNLOAD_ROOT}/R2R_VLNCE_v1-3.zip"
if ! test -s "${R2R_ARCHIVE}"; then
  r2r_download_complete=0
  for attempt in $(seq 1 8); do
    if "${GDOWN_BIN}" --continue \
      "https://drive.google.com/uc?id=${R2R_FILE_ID}" \
      -O "${R2R_ARCHIVE}"
    then
      r2r_download_complete=1
      break
    fi
    delay=$((attempt * 15))
    write_status "running" "download_r2r_retry" \
      "Google Drive attempt ${attempt}/8 failed; retrying in ${delay}s"
    sleep "${delay}"
  done
  test "${r2r_download_complete}" -eq 1
fi
test -s "${R2R_ARCHIVE}"

write_status "running" "extract_r2r" "extracting R2R train and validation splits"
R2R_FINAL="${DATA_ROOT}/datasets/vlnnav/r2r"
R2R_STAGE="${DATA_ROOT}/.extracting_r2r"
if ! test -d "${R2R_FINAL}"; then
  mkdir -p "${R2R_STAGE}" "${DATA_ROOT}/datasets/vlnnav"
  "${HF_PYTHON}" - "${R2R_ARCHIVE}" "${R2R_STAGE}" <<'PY'
import sys
import zipfile
from pathlib import Path

archive, target = map(Path, sys.argv[1:])
with zipfile.ZipFile(archive) as zf:
    bad = zf.testzip()
    if bad is not None:
        raise RuntimeError(f"corrupt zip member: {bad}")
    zf.extractall(target)
PY
  "${HF_PYTHON}" - "${R2R_STAGE}" "${R2R_FINAL}" <<'PY'
import shutil
import sys
from pathlib import Path

stage, final = map(Path, sys.argv[1:])
candidates = []
for directory in [stage, *[p for p in stage.rglob("*") if p.is_dir()]]:
    if ((directory / "train").is_dir()
            and (directory / "val_seen").is_dir()
            and (directory / "val_unseen").is_dir()):
        candidates.append(directory)
if not candidates:
    raise RuntimeError("could not locate extracted R2R split root")
candidates.sort(key=lambda p: len(str(p)))
source = candidates[0]
if final.exists():
    raise RuntimeError(f"refusing to overwrite existing target: {final}")
final.parent.mkdir(parents=True, exist_ok=True)
shutil.move(str(source), str(final))
PY
fi

write_status "running" "verify" "verifying scene assets, R2R splits and checksums"
"${HF_PYTHON}" - \
  "${MP3D_ARCHIVE}" "${R2R_ARCHIVE}" "${MP3D_FINAL}" "${R2R_FINAL}" \
  "${VLNCE_ROOT}" "${VLNCE_SHA}" "${VLNCE_ARCHIVE}" \
  "${MANIFEST_JSON}" "${MP3D_REVISION}" \
  "${MP3D_EXPECTED_BYTES}" "${MP3D_EXPECTED_SHA256}" <<'PY'
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    mp3d_archive_raw,
    r2r_archive_raw,
    mp3d_root_raw,
    r2r_root_raw,
    vlnce_root_raw,
    vlnce_sha,
    vlnce_archive_raw,
    manifest_raw,
    mp3d_revision,
    mp3d_expected_bytes_raw,
    mp3d_expected_sha256,
) = sys.argv[1:]
mp3d_archive = Path(mp3d_archive_raw)
r2r_archive = Path(r2r_archive_raw)
mp3d_root = Path(mp3d_root_raw)
r2r_root = Path(r2r_root_raw)
manifest = Path(manifest_raw)

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

scene_glbs = sorted(mp3d_root.glob("*/*.glb"))
scene_navmeshes = sorted(mp3d_root.glob("*/*.navmesh"))
scene_ids = sorted({path.parent.name for path in scene_glbs})
if len(scene_ids) != 90:
    raise RuntimeError(f"expected 90 MP3D scenes, found {len(scene_ids)}")
if len(scene_navmeshes) < 90:
    raise RuntimeError(f"expected at least 90 navmeshes, found {len(scene_navmeshes)}")

mp3d_archive_sha256 = sha256(mp3d_archive)
if mp3d_archive.stat().st_size != int(mp3d_expected_bytes_raw):
    raise RuntimeError("MP3D archive size does not match pinned LFS metadata")
if mp3d_archive_sha256 != mp3d_expected_sha256:
    raise RuntimeError("MP3D archive SHA256 does not match pinned LFS OID")

split_info = {}
for split in ("train", "val_seen", "val_unseen", "test"):
    directory = r2r_root / split
    candidates = sorted(directory.glob("*.json.gz"))
    episode_file = next((p for p in candidates if not p.name.endswith("_gt.json.gz")), None)
    if episode_file is None:
        raise RuntimeError(f"missing episode json.gz for split {split}")
    with gzip.open(episode_file, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes", payload if isinstance(payload, list) else [])
    split_info[split] = {
        "episode_file": str(episode_file),
        "episode_count": len(episodes),
        "files": [str(path) for path in candidates],
    }

payload = {
    "schema": "nav3r-correctnav-required-data-manifest/v1",
    "status": "complete",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "mp3d": {
        "source": "https://huggingface.co/datasets/Believe0029/MP3D_hab",
        "revision": mp3d_revision,
        "transport": "official endpoint, with hf-mirror resolver fallback to official HF CDN",
        "archive": str(mp3d_archive),
        "archive_bytes": mp3d_archive.stat().st_size,
        "archive_sha256": mp3d_archive_sha256,
        "scene_root": str(mp3d_root),
        "scene_count": len(scene_ids),
        "glb_count": len(scene_glbs),
        "navmesh_count": len(scene_navmeshes),
        "scene_ids": scene_ids,
    },
    "r2r_vlnce_v1_3": {
        "source": "https://github.com/jacobkrantz/VLN-CE#episodes-room-to-room-r2r",
        "google_drive_file_id": "1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm",
        "archive": str(r2r_archive),
        "archive_bytes": r2r_archive.stat().st_size,
        "archive_sha256": sha256(r2r_archive),
        "dataset_root": str(r2r_root),
        "splits": split_info,
    },
    "vlnce_code": {
        "source": "https://github.com/jacobkrantz/VLN-CE",
        "root": vlnce_root_raw,
        "git_sha": vlnce_sha,
        "archive": vlnce_archive_raw,
        "archive_sha256": sha256(Path(vlnce_archive_raw)),
    },
    "not_downloaded": [
        "R2R_VLNCE_v1-3_preprocessed (not required by CorrectNav collection)",
        "RxR_VLNCE_v0 (optional second-stage multilingual data)",
        "CorrectNav checkpoint (separate source)",
        "LLaVA-Video-178K subsets (optional mixed visual data)",
    ],
}
manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

write_status "complete" "verified" "MP3D, R2R v1.3 and VLN-CE code are downloaded and verified"
echo "complete: ${MANIFEST_JSON}"
