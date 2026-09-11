#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${PTV3_PYTHON:-${ROOT}/runtime/ptv3/conda_env/bin/python}"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:?set CORRECTNAV_FIS_GPU_ID}"
SPLIT="${CORRECTNAV_FIS_SPLIT:-train}"
NUM_SHARDS="${CORRECTNAV_FIS_NUM_SHARDS:-6}"
SHARD_INDEX="${CORRECTNAV_FIS_SHARD_INDEX:?set CORRECTNAV_FIS_SHARD_INDEX}"
MAX_ROUTES="${CORRECTNAV_FIS_MAX_ROUTES:-0}"
TAG="correctnav_fis_point_${SPLIT}_shard${SHARD_INDEX}of${NUM_SHARDS}"
if (( MAX_ROUTES > 0 )); then TAG="${TAG}_smoke${MAX_ROUTES}"; fi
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
flock -n 9 || { echo "point shard already running: ${TAG}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${SPLIT}" "${SHARD_INDEX}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p=Path(sys.argv[1]);d={"schema":"nav3r-correctnav-fis-point-status/v1","status":sys.argv[2],"message":sys.argv[3],"split":sys.argv[4],"shard_index":int(sys.argv[5]),"num_shards":int(sys.argv[6]),"updated_at":datetime.now(timezone.utc).isoformat()};t=p.with_suffix(p.suffix+".tmp");t.write_text(json.dumps(d,indent=2)+"\n");os.replace(t,p)
PY
}
trap 'rc=$?; if (( rc != 0 )); then status failed "causal zplusm/Sonata point materialization failed"; fi' EXIT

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
export PYTHONPATH="${ROOT}:${ROOT}/runtime/ptv3/sonata:${PYTHONPATH:-}"
export HF_HOME="${ROOT}/runtime/ptv3/huggingface"
export TORCH_HOME="${ROOT}/runtime/ptv3/torch_cache"
status running "materializing causal zplusm packages and frozen Sonata/PTv3 tokens"
extra=()
(( MAX_ROUTES > 0 )) && extra+=(--max-routes "${MAX_ROUTES}")
"${PYTHON}" "${ROOT}/scripts/materialize_correctnav_fis_point_features.py" \
  --index-jsonl "${ROOT}/runtime/correctnav/fis_cache/index/${SPLIT}.jsonl" \
  --split "${SPLIT}" \
  --shared-root "${ROOT}/runtime/correctnav/fis_cache/shared_routes" \
  --zplusm-weights "${ROOT}/20260723/model/model.safetensors" \
  --zplusm-weights-sha256 68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1 \
  --mvsplat-checkpoint "${ROOT}/20260723/dependencies/mvsplat/re10k.ckpt" \
  --mvsplat-config "${ROOT}/20260723/dependencies/mvsplat/costvolume_re10k.yaml" \
  --sonata-checkpoint "${ROOT}/runtime/ptv3/checkpoints/sonata.pth" \
  --sonata-checkpoint-sha256 c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50 \
  --num-shards "${NUM_SHARDS}" --shard-index "${SHARD_INDEX}" \
  --slow-interval 4 --max-window-frames 8 --point-count 131072 \
  --result-json "${RESULT}" "${extra[@]}"
status complete "causal zplusm/Sonata point feature shard complete"
