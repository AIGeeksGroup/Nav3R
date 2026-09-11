#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-/opt/data/gaomingju/Nav3R0805}"
STATUS_ROOT="${ROOT}/runtime/correctnav/status/formal_20260811"
NUM_SHARDS=6
FIRST_GPU=2

mkdir -p "${STATUS_ROOT}"
for shard in 0 1 2 3 4 5; do
  gpu=$((FIRST_GPU + shard))
  nohup env \
    CORRECTNAV_FIS_GPU_ID="${gpu}" \
    CORRECTNAV_FIS_SPLIT=train \
    CORRECTNAV_FIS_NUM_SHARDS="${NUM_SHARDS}" \
    CORRECTNAV_FIS_SHARD_INDEX="${shard}" \
    bash "${ROOT}/scripts/run_correctnav_fis_rgbd_materialization_h800.sh" \
    >/dev/null 2>&1 &
  printf 'shard=%d gpu=%d pid=%d\n' "${shard}" "${gpu}" "$!"
done
