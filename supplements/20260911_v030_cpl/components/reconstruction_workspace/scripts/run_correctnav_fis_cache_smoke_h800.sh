#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HABITAT_PYTHON="${HABITAT_PYTHON:-/home/ubuntu/miniconda3/envs/nav3r-habitat/bin/python}"
CORRECTNAV_ROOT="${CORRECTNAV_ROOT:-${ROOT}/third_party/CorrectNav}"
DATA_ROOT="${CORRECTNAV_DATA_ROOT:-${ROOT}/runtime/correctnav/data/habitat-data-0.2.5}"
INDEX_ROOT="${CORRECTNAV_FIS_INDEX_ROOT:-${ROOT}/runtime/correctnav/fis_cache/index}"
CACHE_ROOT="${CORRECTNAV_FIS_CACHE_ROOT:-${ROOT}/runtime/correctnav/fis_cache/materialized}"
HABITAT_LAB_ROOT="${CORRECTNAV_HABITAT_LAB_ROOT:-${ROOT}/runtime/correctnav/dependencies/habitat-lab}"
HABITAT_CONFIG="${HABITAT_CONFIG:-${HABITAT_LAB_ROOT}/habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml}"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:-0}"
MAX_EPISODES="${CORRECTNAV_FIS_SMOKE_EPISODES:-1}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
STATUS="${STATUS_ROOT}/correctnav_fis_cache_smoke.json"
LOCK="${STATUS_ROOT}/correctnav_fis_cache_smoke.lock"
LOG="${STATUS_ROOT}/correctnav_fis_cache_smoke.log"
RESERVATION="${STATUS_ROOT}/correctnav_fis_cache_smoke_gpu_reservation.json"
RESULT="${STATUS_ROOT}/correctnav_fis_cache_smoke_result.json"

mkdir -p "${STATUS_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "CorrectNav FIS cache smoke is already running" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

write_status() {
  "${HABITAT_PYTHON}" - "${STATUS}" "$1" "$2" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-cache-smoke-status/v1",
    "status": sys.argv[2],
    "message": sys.argv[3],
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'rc=$?; if (( rc != 0 )); then write_status failed "cache smoke failed; inspect the retained log and result"; fi' EXIT

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi is required" >&2
  exit 2
fi
if (( GPU_ID < 0 || GPU_ID > 3 )); then
  echo "Only physical GPU 0-3 are authorized" >&2
  exit 2
fi

write_status running "waiting for the two-sample GPU idle gate"

sample_gpu() {
  local uuid
  uuid="$(nvidia-smi --id="${GPU_ID}" --query-gpu=uuid --format=csv,noheader,nounits)"
  local pids
  pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}' | sort -n | paste -sd, -)"
  local metrics
  metrics="$(nvidia-smi --id="${GPU_ID}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
  printf '%s|%s\n' "${pids}" "${metrics}"
}

first="$(sample_gpu)"
sleep 31
second="$(sample_gpu)"
first_pids="${first%%|*}"
second_pids="${second%%|*}"
if [[ "${first_pids}" != "${second_pids}" ]]; then
  echo "GPU ${GPU_ID} compute PID set changed during the idle gate" >&2
  exit 3
fi
IFS=',' read -r util1 mem1 <<<"${first#*|}"
IFS=',' read -r util2 mem2 <<<"${second#*|}"
if (( util1 != 0 || util2 != 0 || mem1 >= 4096 || mem2 >= 4096 )); then
  echo "GPU ${GPU_ID} did not pass the two-sample idle gate" >&2
  exit 3
fi

"${HABITAT_PYTHON}" - "${RESERVATION}" "${GPU_ID}" "${first_pids}" "${util1}" "${mem1}" "${second_pids}" "${util2}" "${mem2}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-gpu-two-sample-reservation/v1",
    "status": "passed",
    "physical_gpu": int(sys.argv[2]),
    "sample_interval_seconds": 31,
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
write_status running "materializing one resume-safe R2R train RGB-D/pose trajectory"
"${HABITAT_PYTHON}" "${ROOT}/scripts/collect_r2r_fis_rgbd_cache.py" \
  --correctnav-root "${CORRECTNAV_ROOT}" \
  --habitat-config "${HABITAT_CONFIG}" \
  --data-root "${DATA_ROOT}" \
  --index-jsonl "${INDEX_ROOT}/train.jsonl" \
  --split train \
  --gpu-device-id 0 \
  --max-episodes "${MAX_EPISODES}" \
  --result-json "${RESULT}"
write_status complete "R2R RGB-D/pose cache smoke passed"
