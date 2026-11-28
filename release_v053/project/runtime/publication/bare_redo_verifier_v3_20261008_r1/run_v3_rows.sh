#!/bin/bash
# verifier v3 step 1: rows stream (GPU 5 only, NSH processes of ~1.7 GiB).  Crash-safe resume = re-run the same command.
# Re-run on a new capture: RUN_GLOB=... GT=... BB=... HEAD=... COMMON=... ROWS=... ./run_v3_rows.sh
set -euo pipefail
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
V=$R/publication/bare_redo_verifier_v3_20261008_r1
P1=$R/publication/bare_redo_p1_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
GT=${GT:-$R/publication/bare_redo_gt_train_20261007_r1/gt_clouds/train}
BB=${BB:-$P1/runs/s1_ft_v2/best_backbone.pt}
HEAD=${HEAD:-$P1/runs/s1_ft_v2/best_pointsem.pt}
COMMON=${COMMON:-$P1}
ROWS=${ROWS:-$V/runs/rows_v3}
RUN_GLOB=${RUN_GLOB:-$R/publication/bare_redo_train_capture_20261007_r1/runs/cap_train_chunk*}
NSH=${NSH:-4}
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=${GPU:-5} PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8
cd $V; mkdir -p logs
pids=""
for k in $(seq 0 $((NSH-1))); do
  $PY v3_stream_rows.py --backbone-state $BB --pointsem $HEAD --gt-root $GT --out $ROWS --run-glob "$RUN_GLOB" --common-dir $COMMON --shard $k --nshards $NSH > logs/$(basename $ROWS)_shard$k.log 2>&1 &
  pids="$pids $!"
done
rc=0; for p in $pids; do wait $p || rc=1; done
echo "rows done rc=$rc" > logs/$(basename $ROWS).exit
exit $rc
