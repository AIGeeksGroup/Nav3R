#!/bin/bash
# v2 (review-redo RISK-1): as v1, but right before launch SEED the sup scheduler's other-user GPU history with the MAIN
# scheduler's last-2h other_hist (main view: used - main shards), so the sup budget starts with the other user's recent
# peak instead of an instantaneous reading.  Aborts (no launch) if main reports a failure.  Log: auto_launch_sup_v2.log
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
M=$R/publication/bare_redo_train_capture_20261007_r1
S=$R/publication/bare_redo_train_capture_sup_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
NP=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd "$S" || exit 1
while true; do
  s=$(cd "$M" && $NP status_line_v2.py 2>&1 | tail -1)
  echo "$(date -u +%H:%M:%S) $s" > auto_launch_sup_v2.last
  if echo "$s" | grep -qE "audit_fail=True|n_fail=[1-9]|status=(failed|needs_diagnosis|failure_draining_inflight|stopped)"; then
    echo "$(date -u) MAIN PROBLEM, sup NOT launched: $s" >> auto_launch_sup_v2.log; exit 1
  fi
  if echo "$s" | grep -qE "pending=0 "; then break; fi
  sleep 60
done
if [ -e scheduler.lock ] || [ -e scheduler_status.json ]; then echo "$(date -u) lock/status exists, not launching" >> auto_launch_sup_v2.log; exit 1; fi
$NP - <<'EOF' >> auto_launch_sup_v2.log 2>&1 || exit 1
import json, time
M = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_train_capture_20261007_r1/scheduler_status.json'
o = json.load(open(M)); h = o.get('other_hist') or {}
assert all(str(g) in h and h[str(g)] for g in (4, 6, 7)), 'main other_hist missing'
seed = dict(status='seeded', other_hist={str(g): h[str(g)] for g in (4, 5, 6, 7) if str(g) in h}, retries={}, oom_requeued=0,
            seeded_from=M, seeded_at=time.time())
json.dump(seed, open('scheduler_status.json', 'x'))
print(time.strftime('%c'), 'seeded other_hist peaks (MiB):', {g: max(x[1] for x in v) for g, v in seed['other_hist'].items()})
EOF
echo "$(date -u) main pending=0 -> launching sup: $s" >> auto_launch_sup_v2.log
export PYTHONDONTWRITEBYTECODE=1
exec $PY run_redo_capture_sup_v1.py schedule --arms cap_sup > scheduler.log 2>&1
