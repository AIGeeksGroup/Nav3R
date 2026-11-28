#!/bin/bash
# Stage 0 step 2: launch NSH shards of s0_extract_features_v1.py on one GPU (default GPU 5, 6 shards), detached.
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
GPU="${GPU:-5}"; NSH="${NSH:-6}"
cd "$PKG"; mkdir -p logs features/shards
for k in $(seq 0 $((NSH - 1))); do
  CUDA_VISIBLE_DEVICES=$GPU PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 setsid nohup "$PY" s0_extract_features_v1.py --shard "$k" --nshards "$NSH" > "logs/extract_shard$k.log" 2>&1 < /dev/null &
  echo "shard $k pid $!"
done
