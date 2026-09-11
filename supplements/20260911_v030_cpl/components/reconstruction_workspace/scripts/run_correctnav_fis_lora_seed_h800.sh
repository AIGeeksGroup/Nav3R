#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_ID="${CORRECTNAV_FIS_GPU_ID:-0}"
SEED="${CORRECTNAV_FIS_SEED:-42}"
STAGE="${CORRECTNAV_FIS_STAGE:-lora_sft}"
TRIAL="${CORRECTNAV_FIS_TRIAL:-correctnav_fis_${STAGE}_seed${SEED}}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
STATUS="${STATUS_ROOT}/${TRIAL}.json"
LOCK="${STATUS_ROOT}/${TRIAL}.lock"
LOG="${STATUS_ROOT}/${TRIAL}.log"
RESERVATION="${STATUS_ROOT}/${TRIAL}_gpu_reservation.json"
OUTPUT="${ROOT}/runtime/correctnav/fis_trials/${TRIAL}"
MODEL="${ROOT}/runtime/correctnav/checkpoints/correctnav-ckpt"
VISION="${ROOT}/runtime/correctnav/checkpoints/siglip-so400m-patch14-384"
INDEX="${ROOT}/runtime/correctnav/fis_cache/features/index"
TRAIN_INDEX="${CORRECTNAV_FIS_TRAIN_INDEX:-${INDEX}/train.jsonl}"

mkdir -p "${STATUS_ROOT}" "$(dirname "${OUTPUT}")"
exec 9>"${LOCK}"
flock -n 9 || { echo "trial already running: ${TRIAL}" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${TRIAL}" "${SEED}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-fis-lora-status/v1",
    "status": sys.argv[2],
    "message": sys.argv[3],
    "trial": sys.argv[4],
    "seed": int(sys.argv[5]),
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'rc=$?; if (( rc != 0 )); then status failed "LoRA trial failed; inspect retained log and artifacts"; fi' EXIT

if (( GPU_ID < 0 || GPU_ID > 7 )); then
  echo "Physical GPU must be in range 0-7" >&2
  exit 2
fi
if [[ -e "${OUTPUT}" ]]; then
  echo "Refusing to overwrite trial output: ${OUTPUT}" >&2
  exit 2
fi

status running "validating immutable train and val_seen feature inputs"
"${PYTHON}" "${ROOT}/scripts/train_correctnav_fis_lora.py" \
  --correctnav-root "${ROOT}/third_party/CorrectNav" \
  --model-path "${MODEL}" \
  --vision-tower-path "${VISION}" \
  --train-index "${TRAIN_INDEX}" \
  --val-seen-index "${INDEX}/val_seen.jsonl" \
  --output-dir "${OUTPUT}" \
  --seed "${SEED}" \
  --stage "${STAGE}" \
  --validate-only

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
(( util1 == 0 && util2 == 0 && mem1 < 4096 && mem2 < 4096 )) || { echo "GPU idle gate failed" >&2; exit 3; }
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
export PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
status running "training CorrectNav LoRA and Fast-in-Slow adapters"
extra=()
[[ -n "${CORRECTNAV_FIS_MAX_TRAIN_SAMPLES:-}" ]] && extra+=(--max-train-samples "${CORRECTNAV_FIS_MAX_TRAIN_SAMPLES}")
[[ -n "${CORRECTNAV_FIS_MAX_VAL_SAMPLES:-}" ]] && extra+=(--max-val-samples "${CORRECTNAV_FIS_MAX_VAL_SAMPLES}")
[[ -n "${CORRECTNAV_FIS_INITIAL_ADAPTER:-}" ]] && extra+=(--initial-adapter "${CORRECTNAV_FIS_INITIAL_ADAPTER}")
[[ -n "${CORRECTNAV_FIS_INITIAL_RGB_PROJECTOR:-}" ]] && extra+=(--initial-rgb-projector "${CORRECTNAV_FIS_INITIAL_RGB_PROJECTOR}")
[[ -n "${CORRECTNAV_FIS_INITIAL_LORA:-}" ]] && extra+=(--initial-lora "${CORRECTNAV_FIS_INITIAL_LORA}")
[[ -n "${CORRECTNAV_FIS_MAX_OPTIMIZER_STEPS:-}" ]] && extra+=(--max-optimizer-steps "${CORRECTNAV_FIS_MAX_OPTIMIZER_STEPS}")
"${PYTHON}" "${ROOT}/scripts/train_correctnav_fis_lora.py" \
  --correctnav-root "${ROOT}/third_party/CorrectNav" \
  --model-path "${MODEL}" \
  --vision-tower-path "${VISION}" \
  --train-index "${TRAIN_INDEX}" \
  --val-seen-index "${INDEX}/val_seen.jsonl" \
  --output-dir "${OUTPUT}" \
  --seed "${SEED}" \
  --stage "${STAGE}" \
  --lora-rank 6 \
  --lora-alpha 8 \
  --training-slow-interval "${CORRECTNAV_FIS_TRAINING_SLOW_INTERVAL:-4}" \
  --eval-every "${CORRECTNAV_FIS_EVAL_EVERY:-2000}" \
  "${extra[@]}"
status complete "LoRA trial completed; use val_seen only for checkpoint selection"
