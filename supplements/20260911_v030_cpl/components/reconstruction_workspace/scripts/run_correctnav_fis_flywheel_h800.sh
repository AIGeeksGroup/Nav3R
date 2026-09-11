#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:?set CORRECTNAV_FIS_GPU_ID}"
SEED="${CORRECTNAV_FIS_SEED:?set CORRECTNAV_FIS_SEED}"
NUM_SHARDS="${CORRECTNAV_FIS_NUM_SHARDS:-6}"
SHARD_INDEX="${CORRECTNAV_FIS_SHARD_INDEX:?set CORRECTNAV_FIS_SHARD_INDEX}"
LORA_PATH="${CORRECTNAV_FIS_LORA_PATH:?set CORRECTNAV_FIS_LORA_PATH}"
ADAPTER_PATH="${CORRECTNAV_FIS_ADAPTER_PATH:?set CORRECTNAV_FIS_ADAPTER_PATH}"
MAX_EPISODES="${CORRECTNAV_FIS_MAX_EPISODES:-0}"
SLOW_INTERVAL="${CORRECTNAV_FIS_SLOW_INTERVAL:-4}"
CONFIDENCE_THRESHOLD="${CORRECTNAV_FIS_CONFIDENCE_THRESHOLD:-0.45}"
MAX_POINT_AGE="${CORRECTNAV_FIS_MAX_POINT_AGE:-8}"
TRIAL="${CORRECTNAV_FIS_FLYWHEEL_TRIAL:-flywheel_round1_seed${SEED}}"
OUTPUT_ROOT="${ROOT}/runtime/correctnav/fis_flywheel/${TRIAL}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811/flywheel"
TAG="${TRIAL}_shard${SHARD_INDEX}of${NUM_SHARDS}"
STATUS="${STATUS_ROOT}/${TAG}.json"
LOCK="${STATUS_ROOT}/${TAG}.lock"
LOG="${STATUS_ROOT}/${TAG}.log"
RESERVATION="${STATUS_ROOT}/${TAG}_gpu_reservation.json"
RESULT="${OUTPUT_ROOT}/results/shard${SHARD_INDEX}of${NUM_SHARDS}.json"
CORRECTIONS="${OUTPUT_ROOT}/indices/corrections_shard${SHARD_INDEX}of${NUM_SHARDS}.jsonl"
OUTCOMES="${OUTPUT_ROOT}/indices/outcomes_shard${SHARD_INDEX}of${NUM_SHARDS}.jsonl"
ARTIFACTS="${OUTPUT_ROOT}/artifacts"
POINT_WORKERS="${OUTPUT_ROOT}/point_workers"

(( GPU_ID >= 0 && GPU_ID <= 7 )) || { echo "GPU must be in physical range 0-7" >&2; exit 2; }
(( NUM_SHARDS >= 1 && SHARD_INDEX >= 0 && SHARD_INDEX < NUM_SHARDS )) || {
  echo "invalid shard configuration" >&2; exit 2;
}
mkdir -p "${STATUS_ROOT}" "$(dirname "${RESULT}")" "$(dirname "${CORRECTIONS}")" "${ARTIFACTS}" "${POINT_WORKERS}"
exec 9>"${LOCK}"
flock -n 9 || { echo "flywheel shard already running: ${TAG}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${TRIAL}" "${SEED}" "${SHARD_INDEX}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-flywheel-status/v1",
    "status": sys.argv[2], "message": sys.argv[3], "trial": sys.argv[4],
    "split": "train", "seed": int(sys.argv[5]),
    "shard_index": int(sys.argv[6]), "num_shards": int(sys.argv[7]),
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'rc=$?; if (( rc != 0 )); then status failed "train-only flywheel shard failed; inspect retained log"; fi' EXIT

sample_gpu() {
  local uuid pids metrics
  uuid="$(nvidia-smi --id="${GPU_ID}" --query-gpu=uuid --format=csv,noheader,nounits)"
  pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}' | sort -n | paste -sd, -)"
  metrics="$(nvidia-smi --id="${GPU_ID}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
  printf '%s|%s\n' "${pids}" "${metrics}"
}

status running "waiting for the two-sample GPU idle gate"
first="$(sample_gpu)"
sleep 31
second="$(sample_gpu)"
[[ "${first%%|*}" == "${second%%|*}" ]] || { echo "GPU PID set changed" >&2; exit 3; }
IFS=',' read -r util1 mem1 <<<"${first#*|}"
IFS=',' read -r util2 mem2 <<<"${second#*|}"
(( util1 == 0 && util2 == 0 && mem1 < 4096 && mem2 < 4096 )) || {
  echo "GPU ${GPU_ID} did not pass the idle gate" >&2; exit 3;
}
"${PYTHON}" - "${RESERVATION}" "${GPU_ID}" "${first%%|*}" "${util1}" "${mem1}" "${second%%|*}" "${util2}" "${mem2}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
p=Path(sys.argv[1])
d={
    "schema":"nav3r-gpu-two-sample-reservation/v1", "status":"passed",
    "physical_gpu":int(sys.argv[2]), "sample_interval_seconds":31,
    "samples":[
        {"compute_pids":sys.argv[3],"utilization_percent":int(sys.argv[4]),"memory_mib":int(sys.argv[5])},
        {"compute_pids":sys.argv[6],"utilization_percent":int(sys.argv[7]),"memory_mib":int(sys.argv[8])},
    ],
    "created_at":datetime.now(timezone.utc).isoformat(),
}
t=p.with_suffix(p.suffix+".tmp"); t.write_text(json.dumps(d,indent=2)+"\n"); os.replace(t,p)
PY

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${ROOT}/third_party/VLN-CE:${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab:${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-baselines:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
status running "collecting train-only first-deviation planner corrections"
"${PYTHON}" "${ROOT}/scripts/collect_correctnav_fis_flywheel.py" \
  --correctnav-root "${ROOT}/third_party/CorrectNav" \
  --model-path "${ROOT}/runtime/correctnav/checkpoints/correctnav-ckpt" \
  --vision-tower-path "${ROOT}/runtime/correctnav/checkpoints/siglip-so400m-patch14-384" \
  --lora-path "${LORA_PATH}" --fis-adapter-path "${ADAPTER_PATH}" \
  --vlnce-root "${ROOT}/third_party/VLN-CE" \
  --depth-checkpoint "${ROOT}/runtime/correctnav/checkpoints/ddppo/gibson-4plus-resnet50.pth" \
  --depth-checkpoint-sha256 f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a \
  --zplusm-weights "${ROOT}/20260723/model/model.safetensors" \
  --zplusm-weights-sha256 68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1 \
  --sonata-checkpoint "${ROOT}/runtime/ptv3/checkpoints/sonata.pth" \
  --sonata-checkpoint-sha256 c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50 \
  --point-worker-python "${ROOT}/runtime/ptv3/conda_env/bin/python" \
  --point-worker-root "${POINT_WORKERS}" \
  --sonata-root "${ROOT}/runtime/ptv3/sonata" \
  --data-root "${ROOT}/runtime/correctnav/data/habitat-data-0.2.5" \
  --habitat-config "${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml" \
  --artifact-root "${ARTIFACTS}" \
  --output-jsonl "${CORRECTIONS}" --outcomes-jsonl "${OUTCOMES}" \
  --result-json "${RESULT}" --seed "${SEED}" \
  --num-shards "${NUM_SHARDS}" --shard-index "${SHARD_INDEX}" \
  --max-episodes "${MAX_EPISODES}" --max-steps 162 \
  --max-history-frames 8 --prediction-horizon 4 \
  --slow-interval "${SLOW_INTERVAL}" \
  --confidence-threshold "${CONFIDENCE_THRESHOLD}" \
  --max-point-age "${MAX_POINT_AGE}" \
  --sensor-size 384 --rgb-hfov 120
status complete "train-only flywheel correction shard complete"
