#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:?set CORRECTNAV_FIS_GPU_ID}"
SPLIT="${CORRECTNAV_FIS_SPLIT:-val_seen}"
POLICY_MODE="${CORRECTNAV_FIS_POLICY_MODE:?set CORRECTNAV_FIS_POLICY_MODE}"
GROUP_LABEL="${CORRECTNAV_FIS_GROUP_LABEL:?set CORRECTNAV_FIS_GROUP_LABEL}"
SEED="${CORRECTNAV_FIS_SEED:-42}"
EVALUATION_SEED="${CORRECTNAV_FIS_EVALUATION_SEED:-42}"
NUM_SHARDS="${CORRECTNAV_FIS_NUM_SHARDS:-6}"
SHARD_INDEX="${CORRECTNAV_FIS_SHARD_INDEX:?set CORRECTNAV_FIS_SHARD_INDEX}"
FORMAL="${CORRECTNAV_FIS_FORMAL:-0}"
MAX_EPISODES="${CORRECTNAV_FIS_MAX_EPISODES:-0}"
MAX_ERRORS="${CORRECTNAV_FIS_MAX_ERRORS:-1}"
SAVE_VIDEO="${CORRECTNAV_FIS_SAVE_VIDEO:-0}"
FROZEN_CONFIG="${CORRECTNAV_FIS_FROZEN_CONFIG:-}"
LORA_PATH="${CORRECTNAV_FIS_LORA_PATH:-}"
ADAPTER_PATH="${CORRECTNAV_FIS_ADAPTER_PATH:-}"
FIS_ABLATION="${CORRECTNAV_FIS_ABLATION:-full}"
SLOW_INTERVAL="${CORRECTNAV_FIS_SLOW_INTERVAL:-4}"
CONFIDENCE_THRESHOLD="${CORRECTNAV_FIS_CONFIDENCE_THRESHOLD:-0.45}"
MAX_POINT_AGE="${CORRECTNAV_FIS_MAX_POINT_AGE:-8}"
SAFETY_MARGIN="${CORRECTNAV_FIS_SAFETY_MARGIN:-0.20}"
TRIAL="${CORRECTNAV_FIS_EVAL_TRIAL:-${SPLIT}_${GROUP_LABEL}_seed${SEED}}"

if [[ "${POLICY_MODE}" == "official4" ]]; then
  PREDICTION_HORIZON=6
  MAX_HISTORY_FRAMES=12
  SENSOR_SIZE=1024
  MAX_NEW_TOKENS=4096
else
  PREDICTION_HORIZON=4
  MAX_HISTORY_FRAMES=8
  SENSOR_SIZE=384
  MAX_NEW_TOKENS=128
fi

case "${POLICY_MODE}" in
  official4|single1|single1_zplusm|fis_single1|fis_single1_zplusm) ;;
  *) echo "invalid policy mode: ${POLICY_MODE}" >&2; exit 2 ;;
esac
[[ "${SPLIT}" == "train" || "${SPLIT}" == "val_seen" || "${SPLIT}" == "val_unseen" ]] || {
  echo "invalid split: ${SPLIT}" >&2; exit 2;
}
(( GPU_ID >= 0 && GPU_ID <= 7 )) || { echo "GPU must be in physical range 0-7" >&2; exit 2; }
(( NUM_SHARDS >= 1 && SHARD_INDEX >= 0 && SHARD_INDEX < NUM_SHARDS )) || {
  echo "invalid shard configuration" >&2; exit 2;
}
(( MAX_ERRORS == 1 )) || {
  echo "CorrectNav FIS evaluation is fail-fast and requires max-errors=1" >&2; exit 2;
}
if [[ "${FORMAL}" == "1" ]]; then
  [[ "${SPLIT}" == "val_unseen" && "${MAX_EPISODES}" == "0" && -n "${FROZEN_CONFIG}" ]] || {
    echo "formal evaluation requires full val_unseen and a frozen config" >&2; exit 2;
  }
  SAVE_VIDEO=1
fi
if [[ "${POLICY_MODE}" == fis_* ]]; then
  [[ -n "${LORA_PATH}" && -n "${ADAPTER_PATH}" ]] || {
    echo "FIS evaluation requires frozen LoRA and adapter paths" >&2; exit 2;
  }
fi

if [[ "${FORMAL}" == "1" ]]; then
  OUTPUT_ROOT="${ROOT}/runtime/correctnav/formal_20260811/${TRIAL}"
  STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811/evaluation"
else
  OUTPUT_ROOT="${ROOT}/runtime/correctnav/fis_evaluation/${TRIAL}"
  STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811/val_seen_evaluation"
fi
TAG="${TRIAL}_shard${SHARD_INDEX}of${NUM_SHARDS}"
STATUS="${STATUS_ROOT}/${TAG}.json"
LOCK="${STATUS_ROOT}/${TAG}.lock"
LOG="${STATUS_ROOT}/${TAG}.log"
RESERVATION="${STATUS_ROOT}/${TAG}_gpu_reservation.json"
OUTPUT_JSONL="${OUTPUT_ROOT}/jsonl/shard${SHARD_INDEX}of${NUM_SHARDS}.jsonl"
VIDEO_ROOT="${OUTPUT_ROOT}/videos"
POINT_WORKER_ROOT="${OUTPUT_ROOT}/point_workers"

mkdir -p "${STATUS_ROOT}" "$(dirname "${OUTPUT_JSONL}")" "${POINT_WORKER_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "evaluation shard already running: ${TAG}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${TRIAL}" "${SPLIT}" "${POLICY_MODE}" "${GROUP_LABEL}" "${SEED}" "${EVALUATION_SEED}" "${SHARD_INDEX}" "${NUM_SHARDS}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-evaluation-status/v1",
    "status": sys.argv[2], "message": sys.argv[3], "trial": sys.argv[4],
    "split": sys.argv[5], "policy_mode": sys.argv[6], "group_label": sys.argv[7],
    "seed": int(sys.argv[8]), "model_seed": int(sys.argv[8]),
    "evaluation_seed": int(sys.argv[9]), "shard_index": int(sys.argv[10]),
    "num_shards": int(sys.argv[11]), "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'rc=$?; if (( rc != 0 )); then status failed "evaluation shard failed; inspect retained log and JSONL"; fi' EXIT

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
export PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${ROOT}/third_party/VLN-CE:${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab:${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-baselines:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
args=(
  --policy-mode "${POLICY_MODE}"
  --group-label "${GROUP_LABEL}"
  --seed "${SEED}"
  --evaluation-seed "${EVALUATION_SEED}"
  --correctnav-root "${ROOT}/third_party/CorrectNav"
  --model-path "${ROOT}/runtime/correctnav/checkpoints/correctnav-ckpt"
  --vision-tower-path "${ROOT}/runtime/correctnav/checkpoints/siglip-so400m-patch14-384"
  --data-root "${ROOT}/runtime/correctnav/data/habitat-data-0.2.5"
  --habitat-config "${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml"
  --output-jsonl "${OUTPUT_JSONL}"
  --split "${SPLIT}"
  --num-shards "${NUM_SHARDS}"
  --shard-index "${SHARD_INDEX}"
  --max-episodes "${MAX_EPISODES}"
  --max-errors "${MAX_ERRORS}"
  --prediction-horizon "${PREDICTION_HORIZON}"
  --max-history-frames "${MAX_HISTORY_FRAMES}"
  --max-reconstruction-frames 8
  --max-steps 162
  --success-distance 3.0
  --safety-margin "${SAFETY_MARGIN}"
  --sensor-size "${SENSOR_SIZE}"
  --rgb-hfov 120
  --device-map auto
  --max-new-tokens "${MAX_NEW_TOKENS}"
  --slow-interval "${SLOW_INTERVAL}"
  --confidence-threshold "${CONFIDENCE_THRESHOLD}"
  --max-point-age "${MAX_POINT_AGE}"
  --memory-tokens 16
  --repeatability-max-abs-logit-drift 0.00001
  --fis-ablation "${FIS_ABLATION}"
)
if [[ "${SAVE_VIDEO}" == "1" ]]; then
  args+=(--video-root "${VIDEO_ROOT}" --video-fps 4)
fi
if [[ "${POLICY_MODE}" == single1_zplusm || "${POLICY_MODE}" == fis_single1_zplusm ]]; then
  args+=(
    --zplusm-weights "${ROOT}/20260723/model/model.safetensors"
    --mvsplat-checkpoint "${ROOT}/20260723/dependencies/mvsplat/re10k.ckpt"
    --mvsplat-config "${ROOT}/20260723/dependencies/mvsplat/costvolume_re10k.yaml"
    --zplusm-device cuda:0
  )
fi
if [[ "${POLICY_MODE}" == fis_* ]]; then
  args+=(
    --lora-path "${LORA_PATH}"
    --fis-adapter-path "${ADAPTER_PATH}"
    --vlnce-root "${ROOT}/third_party/VLN-CE"
    --depth-checkpoint "${ROOT}/runtime/correctnav/checkpoints/ddppo/gibson-4plus-resnet50.pth"
    --depth-checkpoint-sha256 f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a
    --zplusm-weights "${ROOT}/20260723/model/model.safetensors"
    --zplusm-weights-sha256 68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1
    --sonata-checkpoint "${ROOT}/runtime/ptv3/checkpoints/sonata.pth"
    --sonata-checkpoint-sha256 c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50
    --point-worker-python "${ROOT}/runtime/ptv3/conda_env/bin/python"
    --point-worker-root "${POINT_WORKER_ROOT}"
    --sonata-root "${ROOT}/runtime/ptv3/sonata"
  )
fi
if [[ "${FORMAL}" == "1" ]]; then
  args+=(--formal --frozen-config-json "${FROZEN_CONFIG}")
fi

status running "running resume-safe paired R2R-CE evaluation shard"
"${PYTHON}" "${ROOT}/scripts/eval_correctnav_r2r_single_gpu.py" "${args[@]}"
status complete "evaluation shard complete"
