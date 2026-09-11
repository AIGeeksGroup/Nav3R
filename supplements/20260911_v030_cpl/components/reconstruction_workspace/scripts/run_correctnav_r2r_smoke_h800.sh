#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
PYTHON="${CORRECTNAV_HABITAT_ENV:-/home/ubuntu/miniconda3/envs/nav3r-habitat}/bin/python"
GPU_ID="${CORRECTNAV_SMOKE_GPU_ID:-3}"
SPLIT="${CORRECTNAV_SMOKE_SPLIT:-val_seen}"
EPISODES="${CORRECTNAV_SMOKE_EPISODES:-1}"
TRIAL="correctnav_rgb_smoke_${SPLIT}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status"
OUTPUT_ROOT="${ROOT}/runtime/correctnav/fis_smoke/${TRIAL}"
STATUS="${STATUS_ROOT}/${TRIAL}.json"
LOCK="${STATUS_ROOT}/${TRIAL}.lock"
LOG="${STATUS_ROOT}/${TRIAL}.log"
RESERVATION="${STATUS_ROOT}/${TRIAL}_gpu_reservation.json"

mkdir -p "${STATUS_ROOT}" "${OUTPUT_ROOT}"
exec 9>"${LOCK}"
flock -n 9 || { echo "CorrectNav RGB smoke is already running" >&2; exit 4; }
exec > >(tee -a "${LOG}") 2>&1

status() {
  "${PYTHON}" - "${STATUS}" "$1" "$2" "${SPLIT}" "${OUTPUT_ROOT}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
target = Path(sys.argv[1])
payload = {
    "schema": "nav3r-correctnav-r2r-smoke-status/v1",
    "status": sys.argv[2], "message": sys.argv[3], "split": sys.argv[4],
    "output_root": sys.argv[5], "updated_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY
}
trap 'rc=$?; if (( rc != 0 )); then status failed "CorrectNav RGB R2R smoke failed; inspect retained log/output"; fi' EXIT

if [[ "${SPLIT}" != "val_seen" && "${SPLIT}" != "val_unseen" ]]; then
  echo "Smoke split must be val_seen or val_unseen" >&2
  exit 2
fi
if (( GPU_ID < 0 || GPU_ID > 3 )); then
  echo "Only physical GPU 0-3 are authorized" >&2
  exit 2
fi

common=(
  --policy-mode single1
  --correctnav-root "${ROOT}/third_party/CorrectNav"
  --model-path "${ROOT}/runtime/correctnav/checkpoints/correctnav-ckpt"
  --vision-tower-path "${ROOT}/runtime/correctnav/checkpoints/siglip-so400m-patch14-384"
  --data-root "${ROOT}/runtime/correctnav/data/habitat-data-0.2.5"
  --habitat-config "${ROOT}/runtime/correctnav/dependencies/habitat-lab/habitat-lab/habitat/config/benchmark/nav/vln_r2r.yaml"
  --output-jsonl "${OUTPUT_ROOT}/episode_metrics.jsonl"
  --video-root "${OUTPUT_ROOT}/videos"
  --split "${SPLIT}"
  --max-episodes "${EPISODES}"
  --sensor-size 384
  --rgb-hfov 120
  --device-map auto
)
status running "validating R2R, model and local SigLIP paths"
"${PYTHON}" "${ROOT}/scripts/eval_correctnav_r2r_single_gpu.py" "${common[@]}" --validate-only

sample_gpu() {
  local uuid pids metrics
  uuid="$(nvidia-smi --id="${GPU_ID}" --query-gpu=uuid --format=csv,noheader,nounits)"
  pids="$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader,nounits | awk -F', ' -v target="${uuid}" '$1 == target {print $2}' | sort -n | paste -sd, -)"
  metrics="$(nvidia-smi --id="${GPU_ID}" --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits | tr -d ' ')"
  printf '%s|%s\n' "${pids}" "${metrics}"
}
status running "waiting for the two-sample GPU idle gate"
first="$(sample_gpu)"; sleep 31; second="$(sample_gpu)"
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
    ], "created_at": datetime.now(timezone.utc).isoformat(),
}
temporary = target.with_suffix(target.suffix + ".tmp")
temporary.write_text(json.dumps(payload, indent=2) + "\n")
os.replace(temporary, target)
PY

export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTHONPATH="${ROOT}:${ROOT}/third_party/CorrectNav:${PYTHONPATH:-}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
status running "executing one real CorrectNav RGB R2R episode with video"
"${PYTHON}" "${ROOT}/scripts/eval_correctnav_r2r_single_gpu.py" "${common[@]}"
summary="${OUTPUT_ROOT}/episode_metrics.summary.json"
test -s "${summary}"
video_count="$(find "${OUTPUT_ROOT}/videos" -type f -name '*.mp4' -size +0c | wc -l)"
(( video_count >= EPISODES )) || { echo "missing non-empty smoke videos" >&2; exit 5; }
status complete "CorrectNav RGB R2R smoke and video passed"
