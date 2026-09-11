#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:?set CORRECTNAV_FIS_GPU_ID}"
SPLIT="${CORRECTNAV_FIS_SPLIT:-train}"
NUM_SHARDS="${CORRECTNAV_FIS_NUM_SHARDS:-6}"
SHARD_INDEX="${CORRECTNAV_FIS_SHARD_INDEX:?set CORRECTNAV_FIS_SHARD_INDEX}"
TAG="correctnav_fis_rgbd_${SPLIT}_shard${SHARD_INDEX}of${NUM_SHARDS}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811"
STATUS="${STATUS_ROOT}/${TAG}.json"
LOCK="${STATUS_ROOT}/${TAG}.lock"
LOG="${STATUS_ROOT}/${TAG}.log"
RESERVATION="${STATUS_ROOT}/${TAG}_gpu_reservation.json"
RESULT="${STATUS_ROOT}/${TAG}_result.json"
CORRECTNAV_ROOT="${ROOT}/third_party/CorrectNav"
DATA_ROOT="${ROOT}/runtime/correctnav/data/habitat-data-0.2.5"
INDEX_ROOT="${ROOT}/runtime/correctnav/fis_cache/index"
HABITAT_CONFIG="${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml"

[[ "${SPLIT}" == "train" || "${SPLIT}" == "val_seen" ]] || {
  echo "formal feature materialization is restricted to train/val_seen" >&2
  exit 2
}
(( GPU_ID >= 0 && GPU_ID <= 7 )) || { echo "GPU must be in physical range 0-7" >&2; exit 2; }
(( NUM_SHARDS >= 1 )) || { echo "NUM_SHARDS must be positive" >&2; exit 2; }
(( SHARD_INDEX >= 0 && SHARD_INDEX < NUM_SHARDS )) || { echo "invalid shard index" >&2; exit 2; }

mkdir -p "${STATUS_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "materialization shard already running: ${TAG}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${SPLIT}" "${SHARD_INDEX}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-rgbd-materialization-status/v1",
    "status": sys.argv[2], "message": sys.argv[3], "split": sys.argv[4],
    "shard_index": int(sys.argv[5]), "num_shards": int(sys.argv[6]),
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'rc=$?; if (( rc != 0 )); then write_status failed "RGB-D materialization failed; inspect retained log"; fi' EXIT

sample_gpu() {
  local uuid pids metrics
  uuid="$(nvidia-smi --id="${GPU_ID}" --query-gpu=uuid --format=csv,noheader,nounits)"
  pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}' | sort -n | paste -sd, -)"
  metrics="$(nvidia-smi --id="${GPU_ID}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
  printf '%s|%s\n' "${pids}" "${metrics}"
}

write_status running "waiting for the two-sample GPU idle gate"
first="$(sample_gpu)"
sleep 31
second="$(sample_gpu)"
[[ "${first%%|*}" == "${second%%|*}" ]] || { echo "GPU PID set changed" >&2; exit 3; }
IFS=',' read -r util1 mem1 <<<"${first#*|}"
IFS=',' read -r util2 mem2 <<<"${second#*|}"
(( util1 == 0 && util2 == 0 && mem1 < 4096 && mem2 < 4096 )) || {
  echo "GPU ${GPU_ID} did not pass the idle gate" >&2
  exit 3
}
"${PYTHON}" - "${RESERVATION}" "${GPU_ID}" "${first%%|*}" "${util1}" "${mem1}" "${second%%|*}" "${util2}" "${mem2}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-gpu-two-sample-reservation/v1", "status": "passed",
    "physical_gpu": int(sys.argv[2]), "sample_interval_seconds": 31,
    "samples": [
        {"compute_pids": sys.argv[3], "utilization_percent": int(sys.argv[4]), "memory_mib": int(sys.argv[5])},
        {"compute_pids": sys.argv[6], "utilization_percent": int(sys.argv[7]), "memory_mib": int(sys.argv[8])},
    ],
    "created_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}:${CORRECTNAV_ROOT}:${PYTHONPATH:-}"
write_status running "materializing resume-safe ${SPLIT} RGB-D/pose shard"
"${PYTHON}" "${ROOT}/scripts/collect_r2r_fis_rgbd_cache.py" \
  --correctnav-root "${CORRECTNAV_ROOT}" \
  --habitat-config "${HABITAT_CONFIG}" \
  --data-root "${DATA_ROOT}" \
  --index-jsonl "${INDEX_ROOT}/${SPLIT}.jsonl" \
  --split "${SPLIT}" \
  --gpu-device-id 0 \
  --num-shards "${NUM_SHARDS}" \
  --shard-index "${SHARD_INDEX}" \
  --result-json "${RESULT}"
write_status complete "resume-safe ${SPLIT} RGB-D/pose shard complete"
