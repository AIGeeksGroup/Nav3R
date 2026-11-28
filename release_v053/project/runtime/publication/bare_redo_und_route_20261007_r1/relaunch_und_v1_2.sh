#!/bin/bash
# After the draining v1_1 und scheduler exits (scheduler.lock gone): repair post-failed runs with v1_2 (label_v3_2 depth
# tolerance), then relaunch the v1_2 scheduler (it re-reads other_hist / retries from scheduler_status.json).
# Log: relaunch_und_v1_2.log
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
U=$R/publication/bare_redo_und_route_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd "$U" || exit 1
export PYTHONDONTWRITEBYTECODE=1
while [ -e scheduler.lock ]; do sleep 60; done
echo "$(date -u) v1_1 scheduler exited; status: $(python3 -c "import json;d=json.load(open('scheduler_status.json'));print(d.get('status'),d.get('completed'))")" >> relaunch_und_v1_2.log
for g in 6 7 4; do
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits -i $g)
  if [ "$free" -ge 14336 ]; then
    echo "$(date -u) repair on GPU $g (free $free MiB)" >> relaunch_und_v1_2.log
    $PY run_und_capture_v1_2.py repair --gpu $g >> relaunch_und_v1_2.log 2>&1 || { echo "$(date -u) REPAIR FAILED rc=$?" >> relaunch_und_v1_2.log; exit 1; }
    break
  fi
done
echo "$(date -u) repair done -> launching v1_2 scheduler" >> relaunch_und_v1_2.log
exec $PY run_und_capture_v1_2.py schedule --arms und_route > scheduler_v1_2.log 2>&1
