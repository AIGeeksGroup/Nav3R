#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="${PROJECT_ROOT:-/opt/data/gaomingju/Nav3R0805}"
LOCAL_ROOT="${OBJECTNAV_LOCAL_ROOT:-/mnt/nvme/home/conda_envs/Nav3R_ObjectNav}"
MAIN_PYTHON="${OBJECTNAV_MAIN_PYTHON:-${LOCAL_ROOT}/envs/habitat-correctnav/bin/python}"
PTV3_PYTHON="${OBJECTNAV_PTV3_PYTHON:-${LOCAL_ROOT}/envs/ptv3/bin/python}"
SONATA_ROOT="${OBJECTNAV_SONATA_ROOT:-${LOCAL_ROOT}/sources/sonata_codeload}"
OUTPUT_ROOT="${OBJECTNAV_OUTPUT_ROOT:-${PROJECT_ROOT}/runtime/objectnav_hm3d_v2/online_20260814}"
PHYSICAL_GPU="${OBJECTNAV_GPU:-0}"
SHARD_INDEX="${OBJECTNAV_SHARD_INDEX:-0}"
NUM_SHARDS="${OBJECTNAV_NUM_SHARDS:-4}"
EPISODE_COUNT="${OBJECTNAV_EPISODE_COUNT:-12}"
EXCLUDE_IDENTITIES="${OBJECTNAV_EXCLUDE_IDENTITIES:-}"
MODE="${1:-run}"

[[ -x "${MAIN_PYTHON}" ]] || { echo "missing main Python: ${MAIN_PYTHON}" >&2; exit 2; }
mkdir -p "${OUTPUT_ROOT}/logs"
export TMPDIR="${LOCAL_ROOT}/tmp"
export PYTHONPYCACHEPREFIX="${LOCAL_ROOT}/pycache"
mkdir -p "${TMPDIR}" "${PYTHONPYCACHEPREFIX}"
SONATA_CHECKPOINT="${PROJECT_ROOT}/runtime/ptv3/checkpoints/sonata.pth"
SONATA_SHA="c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"

COMMON=(
  --project-root "${PROJECT_ROOT}"
  --dataset-root "${PROJECT_ROOT}/runtime/habitat/data/datasets/objectnav_hm3d_v2"
  --scene-root "${PROJECT_ROOT}/runtime/habitat/data/scene_datasets/hm3d"
  --split val
  --output-root "${OUTPUT_ROOT}"
  --episode-count "${EPISODE_COUNT}"
  --selection-seed 20260814
  --max-steps 200
  --success-distance 0.1
  --sensor-size 384
  --hfov 90
)
if [[ -n "${EXCLUDE_IDENTITIES}" ]]; then
  IFS=',' read -r -a EXCLUDED_EPISODES <<< "${EXCLUDE_IDENTITIES}"
  for identity in "${EXCLUDED_EPISODES[@]}"; do
    COMMON+=(--exclude-episode-identity "${identity}")
  done
fi

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export PYTHONPATH="${PROJECT_ROOT}:${PROJECT_ROOT}/third_party/CorrectNav:${PYTHONPATH:-}"

if [[ "${MODE}" == "aggregate" ]]; then
  "${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_objectnav_hm3d_online.py" \
    "${COMMON[@]}" --aggregate-only
  exit 0
fi

export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
if [[ "${MODE}" == "preflight" ]]; then
  "${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_objectnav_hm3d_online.py" \
    "${COMMON[@]}" --preflight-only --gpu-index 0
  exit 0
fi

"${MAIN_PYTHON}" "${PROJECT_ROOT}/scripts/run_objectnav_hm3d_online.py" \
  "${COMMON[@]}" \
  --correctnav-root "${PROJECT_ROOT}/third_party/CorrectNav" \
  --model-path "${PROJECT_ROOT}/runtime/correctnav/checkpoints/correctnav-ckpt" \
  --vision-tower-path "${PROJECT_ROOT}/runtime/correctnav/checkpoints/siglip-so400m-patch14-384" \
  --ptv3-python "${PTV3_PYTHON}" \
  --ptv3-worker "${PROJECT_ROOT}/scripts/ptv3_objectnav_worker.py" \
  --sonata-root "${SONATA_ROOT}" \
  --sonata-checkpoint "${SONATA_CHECKPOINT}" \
  --sonata-sha256 "${SONATA_SHA}" \
  --gpu-index 0 \
  --shard-index "${SHARD_INDEX}" \
  --num-shards "${NUM_SHARDS}" \
  2>&1 | tee -a "${OUTPUT_ROOT}/logs/shard${SHARD_INDEX}of${NUM_SHARDS}.log"
