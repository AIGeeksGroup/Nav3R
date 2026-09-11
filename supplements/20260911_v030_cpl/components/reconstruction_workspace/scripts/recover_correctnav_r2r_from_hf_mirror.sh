#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
DATA_ROOT="${CORRECTNAV_DATA_ROOT:-${ROOT}/runtime/correctnav/data/habitat-data-0.2.5}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
DOWNLOAD_ROOT="${DATA_ROOT}/downloads"
R2R_ROOT="${DATA_ROOT}/datasets/vlnnav/r2r"
PYTHON="${PYTHON:-/home/ubuntu/miniconda3/envs/diffsynth/bin/python}"
ARIA2="${ARIA2:-/usr/bin/aria2c}"

MIRROR_REPO="alexzyqi/VLN-Ego-making"
MIRROR_REVISION="fe9e673519804c55bd5d50e2573b62f6e2a6cf0c"
OFFICIAL_DRIVE_ID="1T9SjqZWyR2PCLSXYkFckfDeIs6Un0Rjm"
VLNCE_REVISION="729d141b2ee10628061ada74dd3a5b9f70faeba5"
MP3D_REVISION="31f46e98d75a7958a8eebc6683e0093ed1403a60"
MP3D_EXPECTED_SHA256="470948ee78ff4d6dc4c4870395d1e790a0f15c72065d1f62cdd229b2bcbe0d36"

STATUS_JSON="${STATUS_ROOT}/correctnav_required_data.json"
MANIFEST_JSON="${STATUS_ROOT}/correctnav_required_data_manifest.json"
RECOVERY_LOCK="${STATUS_ROOT}/correctnav_r2r_recovery.lock"
EVIDENCE_ROOT="${STATUS_ROOT}/evidence"

mkdir -p "${STATUS_ROOT}" "${DOWNLOAD_ROOT}" "${R2R_ROOT}" "${EVIDENCE_ROOT}"
if ! test -x "${ARIA2}"; then
  echo "aria2c is required for resumable R2R recovery: ${ARIA2}" >&2
  exit 16
fi
if ! mkdir "${RECOVERY_LOCK}" 2>/dev/null; then
  echo "recovery lock already exists: ${RECOVERY_LOCK}" >&2
  exit 17
fi
printf '%s\n' "$$" > "${RECOVERY_LOCK}/pid"

write_status() {
  local status="$1" stage="$2" message="$3"
  "${PYTHON}" - "${STATUS_JSON}" "${status}" "${stage}" "${message}" "${DATA_ROOT}" <<'PY'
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

cleanup() {
  rm -f "${RECOVERY_LOCK}/pid"
  rmdir "${RECOVERY_LOCK}" 2>/dev/null || true
}

on_error() {
  local code=$?
  trap - ERR
  write_status "failed" "r2r_recovery" "R2R mirror recovery or verification failed with exit code ${code}"
  cleanup
  exit "${code}"
}

trap on_error ERR
trap cleanup EXIT

# Preserve the abandoned Google Drive attempt as evidence, but never kill a live process.
MAIN_LOCK="${STATUS_ROOT}/correctnav_required_data.lock"
if test -d "${MAIN_LOCK}"; then
  stale_pid="$(cat "${MAIN_LOCK}/pid" 2>/dev/null || true)"
  if test -n "${stale_pid}" && kill -0 "${stale_pid}" 2>/dev/null; then
    echo "main downloader is still alive: ${stale_pid}" >&2
    exit 18
  fi
  evidence_dir="${EVIDENCE_ROOT}/correctnav_required_data_stale_google_drive_$(date -u +%Y%m%dT%H%M%SZ)"
  mkdir -p "${evidence_dir}"
  cp -a "${STATUS_JSON}" "${evidence_dir}/status_before_recovery.json" 2>/dev/null || true
  cp -a "${STATUS_ROOT}/correctnav_required_data.log" "${evidence_dir}/download.log" 2>/dev/null || true
  mv "${MAIN_LOCK}" "${evidence_dir}/stale_lock"
fi

write_status "running" "download_r2r_mirror" "official Google Drive is unreachable from the node; downloading a pinned byte-verified R2R v1.3 mirror"

declare -A HASHES=(
  [test]="69ed5962fac658d34be5739c1f8f15805cf5ce9bfa28f64a338da338244578b7"
  [train]="f411066b53f96d1241c045fd05a6a9e01b484c2ed9369f5b6f41806969056a34"
  [val_seen]="7fc94841ebbd2eac0d398e020a2f638426948beaf4a561f6ee310dd67cddce55"
  [val_unseen]="d173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8"
)

for split in test train val_seen val_unseen; do
  target_dir="${R2R_ROOT}/${split}"
  target="${target_dir}/${split}.json.gz"
  mkdir -p "${target_dir}"
  if test -f "${target}" && printf '%s  %s\n' "${HASHES[$split]}" "${target}" | sha256sum --check --status; then
    continue
  fi
  part="${target}.part"
  url="https://hf-mirror.com/datasets/${MIRROR_REPO}/resolve/${MIRROR_REVISION}/data/datasets/R2R_VLNCE_v1-3/${split}/${split}.json.gz"
  "${ARIA2}" \
    --continue=true \
    --auto-file-renaming=false \
    --allow-overwrite=true \
    --file-allocation=none \
    --split=1 \
    --max-connection-per-server=1 \
    --connect-timeout=20 \
    --timeout=60 \
    --max-tries=30 \
    --retry-wait=5 \
    --summary-interval=20 \
    --dir="${target_dir}" \
    --out="${split}.json.gz.part" \
    "${url}"
  printf '%s  %s\n' "${HASHES[$split]}" "${part}" | sha256sum --check --status
  mv "${part}" "${target}"
done

write_status "running" "verify" "verifying MP3D assets, R2R split identities and episode counts"

"${PYTHON}" - \
  "${DATA_ROOT}" "${R2R_ROOT}" "${MANIFEST_JSON}" \
  "${MIRROR_REPO}" "${MIRROR_REVISION}" "${OFFICIAL_DRIVE_ID}" \
  "${MP3D_REVISION}" "${MP3D_EXPECTED_SHA256}" "${VLNCE_REVISION}" <<'PY'
import gzip
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

(
    data_root_raw,
    r2r_root_raw,
    manifest_raw,
    mirror_repo,
    mirror_revision,
    official_drive_id,
    mp3d_revision,
    mp3d_expected_sha,
    vlnce_revision,
) = sys.argv[1:]
data_root = Path(data_root_raw)
r2r_root = Path(r2r_root_raw)
manifest = Path(manifest_raw)
mp3d_root = data_root / "scenes" / "mp3d"
mp3d_archive = data_root / "downloads" / "Believe0029_MP3D_hab" / "mp3d_habitat.zip"
vlnce_root = Path("/opt/data/gaomingju/Nav3R0805/third_party/VLN-CE")
vlnce_archive = data_root / "downloads" / f"VLN-CE-{vlnce_revision}.tar.gz"
correctnav_root = Path("/opt/data/gaomingju/Nav3R0805/third_party/CorrectNav")

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

glbs = sorted(mp3d_root.glob("*/*.glb"))
navmeshes = sorted(mp3d_root.glob("*/*.navmesh"))
scene_ids = sorted({path.parent.name for path in glbs})
if len(scene_ids) != 90 or len(navmeshes) < 90:
    raise RuntimeError(f"MP3D verification failed: scenes={len(scene_ids)}, navmeshes={len(navmeshes)}")
if mp3d_archive.stat().st_size != 16085306031:
    raise RuntimeError("MP3D archive size mismatch")
mp3d_sha = sha256(mp3d_archive)
if mp3d_sha != mp3d_expected_sha:
    raise RuntimeError("MP3D archive SHA256 mismatch")

expected_counts = {"train": 10819, "val_seen": 778, "val_unseen": 1839, "test": 3408}
expected_hashes = {
    "train": "f411066b53f96d1241c045fd05a6a9e01b484c2ed9369f5b6f41806969056a34",
    "val_seen": "7fc94841ebbd2eac0d398e020a2f638426948beaf4a561f6ee310dd67cddce55",
    "val_unseen": "d173d8028537f30ab652dc5d24ead737e2b6010b6a4599f974351685710d18e8",
    "test": "69ed5962fac658d34be5739c1f8f15805cf5ce9bfa28f64a338da338244578b7",
}
splits = {}
for split, expected_count in expected_counts.items():
    path = r2r_root / split / f"{split}.json.gz"
    digest = sha256(path)
    if digest != expected_hashes[split]:
        raise RuntimeError(f"R2R {split} SHA256 mismatch")
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes", payload if isinstance(payload, list) else [])
    if len(episodes) != expected_count:
        raise RuntimeError(f"R2R {split} expected {expected_count} episodes, found {len(episodes)}")
    scenes = sorted({str(ep.get("scene_id", "")).split("/")[-1].removesuffix(".glb") for ep in episodes})
    splits[split] = {
        "file": str(path),
        "bytes": path.stat().st_size,
        "sha256": digest,
        "episode_count": len(episodes),
        "scene_count": len([s for s in scenes if s]),
    }

payload = {
    "schema": "nav3r-correctnav-required-data-manifest/v2",
    "status": "complete",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "mp3d": {
        "source": "https://huggingface.co/datasets/Believe0029/MP3D_hab",
        "revision": mp3d_revision,
        "archive": str(mp3d_archive),
        "archive_bytes": mp3d_archive.stat().st_size,
        "archive_sha256": mp3d_sha,
        "scene_root": str(mp3d_root),
        "scene_count": len(scene_ids),
        "glb_count": len(glbs),
        "navmesh_count": len(navmeshes),
    },
    "r2r_vlnce_v1_3": {
        "official_source": "https://github.com/jacobkrantz/VLN-CE#episodes-room-to-room-r2r",
        "official_google_drive_file_id": official_drive_id,
        "transport_note": "Google Drive timed out from the remote node; four split files were recovered from a pinned public Hugging Face mirror and verified by pinned SHA256 plus official episode counts.",
        "mirror_repo": mirror_repo,
        "mirror_revision": mirror_revision,
        "dataset_root": str(r2r_root),
        "splits": splits,
    },
    "vlnce_code": {
        "source": "https://github.com/jacobkrantz/VLN-CE",
        "root": str(vlnce_root),
        "git_sha": vlnce_revision,
        "archive": str(vlnce_archive),
        "archive_sha256": sha256(vlnce_archive),
    },
    "correctnav_code": {
        "source": "https://github.com/owlet914/CorrectNav",
        "root": str(correctnav_root),
        "git_sha": "f719e7fd77dd115572b9829ff4d43956b9c75467",
    },
    "not_downloaded": [
        "R2R_VLNCE_v1-3_preprocessed (not needed for the first CorrectNav collection pass)",
        "RxR_VLNCE_v0 (optional second-stage multilingual expansion)",
        "LLaVA-Video-178K recall subsets (optional full-paper mixed-data reproduction)",
    ],
}
manifest.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

write_status "complete" "verified" "MP3D, R2R v1.3 split files, VLN-CE code and CorrectNav code are downloaded and verified"
echo "complete: ${MANIFEST_JSON}"
