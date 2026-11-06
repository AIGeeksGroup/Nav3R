#!/bin/bash
# Launch the sup145 scheduler once the MAIN train600 scheduler has launched everything (pending == 0) and is healthy.
# Aborts (does not launch) if the main scheduler reports a failure / audit failure.  Log: auto_launch_sup_v1.log
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
M=$R/publication/bare_redo_train_capture_20261007_r1
S=$R/publication/bare_redo_train_capture_sup_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
NP=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd "$S" || exit 1
while true; do
  s=$(cd "$M" && $NP status_line_v2.py 2>&1 | tail -1)
  echo "$(date -u +%H:%M:%S) $s" > auto_launch_sup_v1.last
  if echo "$s" | grep -qE "audit_fail=True|n_fail=[1-9]|status=(failed|needs_diagnosis|failure_draining_inflight|stopped)"; then
    echo "$(date -u) MAIN PROBLEM, sup NOT launched: $s" >> auto_launch_sup_v1.log; exit 1
  fi
  if echo "$s" | grep -qE "pending=0 "; then break; fi
  sleep 60
done
echo "$(date -u) main pending=0 -> launching sup: $s" >> auto_launch_sup_v1.log
if [ -e scheduler.lock ]; then echo "$(date -u) scheduler.lock exists, not launching" >> auto_launch_sup_v1.log; exit 1; fi
export PYTHONDONTWRITEBYTECODE=1
exec $PY run_redo_capture_sup_v1.py schedule --arms cap_sup > scheduler.log 2>&1
