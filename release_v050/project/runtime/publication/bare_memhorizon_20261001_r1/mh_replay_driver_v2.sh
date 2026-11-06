#!/bin/bash
# (v2: runs mh_replay_v3.py) Replay completed inflow episodes in rounds while the capture runs (PREREG_MEMHORIZON_ZH.md). N processes on GPU list G.
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
A=$R/publication/bare_memhorizon_20261001_r1; K=$R/publication/bare_memhorizon_inflow_20261001_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
G=${G:-7}; N=${N:-1}
log() { echo "$(date -u +%FT%TZ) $*" >> $A/logs/replay_driver_v2.log; }
while true; do
  if [ -f $A/REPLAY_DRIVER_V2_STOP ]; then log "stop file"; break; fi
  st=$(python3 -c "import json; print(json.load(open('$K/scheduler_status.json'))['status'])" 2>/dev/null)
  gpus=(${G//,/ }); log "round start N=$N G=$G capture=$st"
  for i in $(seq 0 $((N-1))); do
    g=${gpus[$((i % ${#gpus[@]}))]}
    CUDA_VISIBLE_DEVICES=$g PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=8 $PY $A/mh_replay_v3.py --shard $i --nshards $N --out $A/runs/replay_v1 >> $A/logs/replay_v3_shard$i.log 2>&1 &
  done
  wait
  log "round end"
  if [ "$st" != "running" ]; then log "capture no longer running ($st) and the last round finished"; break; fi
  sleep 600
done
