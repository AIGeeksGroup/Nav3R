#!/bin/bash
# Stage 0 step 2c: export trainer inputs for all four variants (sonata first: it writes the shared feature cache).
set -euo pipefail
PKG="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
cd "$PKG"; export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
echo "== sonata $(date -u)"; $PY s0_export_trainer_inputs_v1.py --encoder sonata
echo "== sonata_shuf $(date -u)"; $PY s0_export_trainer_inputs_v1.py --encoder sonata --shuffle-seed 20261008
echo "== s1 $(date -u)"; $PY s0_export_trainer_inputs_v1.py --encoder s1
echo "== s1_shuf $(date -u)"; $PY s0_export_trainer_inputs_v1.py --encoder s1 --shuffle-seed 20261008
echo "== done $(date -u)"
