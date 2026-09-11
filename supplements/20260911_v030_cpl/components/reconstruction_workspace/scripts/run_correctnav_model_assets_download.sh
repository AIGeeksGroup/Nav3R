#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${PYTHON:-/home/ubuntu/miniconda3/envs/diffsynth/bin/python}"
ARIA2="${ARIA2:-/usr/bin/aria2c}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
CHECKPOINT_ROOT="${ROOT}/runtime/correctnav/checkpoints"
CORRECTNAV_ROOT="${CHECKPOINT_ROOT}/correctnav-ckpt"
DDPPO_ROOT="${CHECKPOINT_ROOT}/ddppo"
STATUS_JSON="${STATUS_ROOT}/correctnav_model_assets.json"
MANIFEST_JSON="${STATUS_ROOT}/correctnav_model_assets_manifest.json"
LOCK_DIR="${STATUS_ROOT}/correctnav_model_assets.lock"
LOG_PATH="${STATUS_ROOT}/correctnav_model_assets.log"

CORRECTNAV_SHARE_ID="AAFD453AC93DEE4A5F8C84C14CC73D0AC1"
DDPPO_NAME="gibson-4plus-resnet50.pth"
DDPPO_URL="https://dl.fbaipublicfiles.com/habitat/data/baselines/v1/ddppo/ddppo-models/${DDPPO_NAME}"

mkdir -p "${STATUS_ROOT}" "${CORRECTNAV_ROOT}" "${DDPPO_ROOT}"

write_status() {
  local status="$1" stage="$2" message="$3"
  "${PYTHON}" - "${STATUS_JSON}" "${status}" "${stage}" "${message}" <<'PY'
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-model-assets-status/v1",
    "status": sys.argv[2],
    "stage": sys.argv[3],
    "message": sys.argv[4],
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY
}

cleanup() {
  rm -f "${LOCK_DIR}/pid"
  rmdir "${LOCK_DIR}" 2>/dev/null || true
}

on_error() {
  local code=$?
  trap - ERR
  write_status failed model_assets "asset download or verification failed with exit code ${code}"
  cleanup
  exit "${code}"
}

if ! mkdir "${LOCK_DIR}" 2>/dev/null; then
  existing_pid="$(cat "${LOCK_DIR}/pid" 2>/dev/null || true)"
  if test -n "${existing_pid}" && kill -0 "${existing_pid}" 2>/dev/null; then
    echo "download already running: ${existing_pid}" >&2
    exit 17
  fi
  echo "stale lock requires audit: ${LOCK_DIR}" >&2
  exit 18
fi
printf '%s\n' "$$" > "${LOCK_DIR}/pid"
trap on_error ERR
trap cleanup EXIT

write_status running correctnav_checkpoint "downloading the official CorrectNav checkpoint-1400 share"
"${PYTHON}" "${ROOT}/scripts/download_correctnav_weights_remote.py" \
  --share-id "${CORRECTNAV_SHARE_ID}" \
  --output "${CORRECTNAV_ROOT}"

write_status running ddppo_depth "downloading the Gibson-only DD-PPO ResNet50 depth checkpoint"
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
  --dir="${DDPPO_ROOT}" \
  --out="${DDPPO_NAME}" \
  "${DDPPO_URL}"

write_status running verify "verifying checkpoint structure and computing SHA256 identities"
"${PYTHON}" - \
  "${CORRECTNAV_ROOT}" "${DDPPO_ROOT}/${DDPPO_NAME}" "${MANIFEST_JSON}" <<'PY'
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

correctnav_root = Path(sys.argv[1])
ddppo_path = Path(sys.argv[2])
manifest_path = Path(sys.argv[3])

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

download_manifest = json.loads(
    (correctnav_root / "download_manifest.json").read_text(encoding="utf-8")
)
expected = {entry["name"]: int(entry["size"]) for entry in download_manifest["files"]}
required = {
    "config.json",
    "generation_config.json",
    "model.safetensors.index.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
}
missing = sorted(required - set(expected))
if missing:
    raise RuntimeError(f"CorrectNav share is missing required files: {missing}")
for name, size in expected.items():
    path = correctnav_root / name
    if not path.is_file() or path.stat().st_size != size:
        raise RuntimeError(f"CorrectNav file mismatch: {path}")

index = json.loads(
    (correctnav_root / "model.safetensors.index.json").read_text(encoding="utf-8")
)
referenced_shards = sorted(set(index["weight_map"].values()))
for name in referenced_shards:
    if name not in expected:
        raise RuntimeError(f"Index references an absent shard: {name}")

if not ddppo_path.is_file() or ddppo_path.stat().st_size < 40_000_000:
    raise RuntimeError("DD-PPO depth checkpoint is absent or unexpectedly small")

payload = {
    "schema": "nav3r-correctnav-model-assets-manifest/v1",
    "status": "complete",
    "created_at": datetime.now(timezone.utc).isoformat(),
    "correctnav": {
        "source": "https://disk.pku.edu.cn/link/AAFD453AC93DEE4A5F8C84C14CC73D0AC1",
        "share_title": "correctnav-ckpt",
        "checkpoint_root": str(correctnav_root),
        "file_count": len(expected),
        "total_bytes": sum(expected.values()),
        "model_shards": [
            {
                "name": name,
                "bytes": (correctnav_root / name).stat().st_size,
                "sha256": sha256(correctnav_root / name),
            }
            for name in referenced_shards
        ],
        "config_sha256": sha256(correctnav_root / "config.json"),
        "index_sha256": sha256(correctnav_root / "model.safetensors.index.json"),
    },
    "ddppo_depth": {
        "source": "https://dl.fbaipublicfiles.com/habitat/data/baselines/v1/ddppo/ddppo-models/gibson-4plus-resnet50.pth",
        "training_data": "Gibson 4+ only",
        "mp3d_validation_leakage": False,
        "path": str(ddppo_path),
        "bytes": ddppo_path.stat().st_size,
        "sha256": sha256(ddppo_path),
    },
}
manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

write_status complete verified "CorrectNav checkpoint and DD-PPO ResNet50 depth checkpoint are downloaded and verified"
echo "complete: ${MANIFEST_JSON}"
