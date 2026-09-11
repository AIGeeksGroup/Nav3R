#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:?set CORRECTNAV_FIS_GPU_ID}"
SPLIT="${CORRECTNAV_FIS_SPLIT:-train}"
NUM_SHARDS="${CORRECTNAV_FIS_NUM_SHARDS:-6}"
SHARD_INDEX="${CORRECTNAV_FIS_SHARD_INDEX:?set CORRECTNAV_FIS_SHARD_INDEX}"
TAG="correctnav_fis_depth_${SPLIT}_shard${SHARD_INDEX}of${NUM_SHARDS}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811"
STATUS="${STATUS_ROOT}/${TAG}.json"
LOCK="${STATUS_ROOT}/${TAG}.lock"
LOG="${STATUS_ROOT}/${TAG}.log"
RESULT="${STATUS_ROOT}/${TAG}_result.json"
RESERVATION="${STATUS_ROOT}/${TAG}_gpu_reservation.json"

[[ "${SPLIT}" == "train" || "${SPLIT}" == "val_seen" ]] || exit 2
(( GPU_ID >= 0 && GPU_ID <= 7 )) || exit 2
mkdir -p "${STATUS_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "depth shard already running: ${TAG}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${SPLIT}" "${SHARD_INDEX}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p=Path(sys.argv[1]); d={"schema":"nav3r-correctnav-fis-depth-status/v1","status":sys.argv[2],"message":sys.argv[3],"split":sys.argv[4],"shard_index":int(sys.argv[5]),"num_shards":int(sys.argv[6]),"updated_at":datetime.now(timezone.utc).isoformat()}; t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); os.replace(t,p)
PY
}
trap 'rc=$?; if (( rc != 0 )); then status failed "depth feature materialization failed"; fi' EXIT

sample_gpu() {
  local uuid pids metrics
  uuid="$(nvidia-smi --id="${GPU_ID}" --query-gpu=uuid --format=csv,noheader,nounits)"
  pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}' | sort -n | paste -sd, -)"
  metrics="$(nvidia-smi --id="${GPU_ID}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
  printf '%s|%s\n' "${pids}" "${metrics}"
}
status running "waiting for the two-sample GPU idle gate"
first="$(sample_gpu)"; sleep 31; second="$(sample_gpu)"
[[ "${first%%|*}" == "${second%%|*}" ]] || exit 3
IFS=',' read -r util1 mem1 <<<"${first#*|}"; IFS=',' read -r util2 mem2 <<<"${second#*|}"
(( util1 == 0 && util2 == 0 && mem1 < 4096 && mem2 < 4096 )) || exit 3
"${PYTHON}" - "${RESERVATION}" "${GPU_ID}" <<'PY'
import json,os,sys
from datetime import datetime,timezone
from pathlib import Path
p=Path(sys.argv[1]);d={"schema":"nav3r-gpu-two-sample-reservation/v1","status":"passed","physical_gpu":int(sys.argv[2]),"sample_interval_seconds":31,"created_at":datetime.now(timezone.utc).isoformat()};t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(d,indent=2)+"\n");os.replace(t,p)
PY

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}:${ROOT}/third_party/VLN-CE:${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab:${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-baselines:${PYTHONPATH:-}"
status running "materializing frozen DD-PPO depth tokens"
"${PYTHON}" "${ROOT}/scripts/materialize_correctnav_fis_depth_features.py" \
  --index-jsonl "${ROOT}/runtime/correctnav/fis_cache/index/${SPLIT}.jsonl" \
  --split "${SPLIT}" \
  --shared-root "${ROOT}/runtime/correctnav/fis_cache/shared_routes" \
  --vlnce-root "${ROOT}/third_party/VLN-CE" \
  --checkpoint "${ROOT}/runtime/correctnav/checkpoints/ddppo/gibson-4plus-resnet50.pth" \
  --expected-checkpoint-sha256 f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a \
  --num-shards "${NUM_SHARDS}" --shard-index "${SHARD_INDEX}" \
  --result-json "${RESULT}"
status complete "frozen DD-PPO depth token shard complete"
