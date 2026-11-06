#!/bin/bash
# Launch the UND route capture (v1_1: fixed GT semantics) once the sup145 train capture is complete.  Seeds the und
# scheduler's other-user GPU history with the SUP scheduler's last-2h other_hist (sup view: used - (sup + main shards)),
# so the und budget starts with the other user's recent peak (review-redo RISK-1 lesson).  Log: auto_launch_und_v1.log
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
S=$R/publication/bare_redo_train_capture_sup_20261007_r1
U=$R/publication/bare_redo_und_route_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
NP=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/miniconda3/envs/physbench-objectnav-main/bin/python
cd "$U" || exit 1
while true; do
  s=$(cd "$S" && $NP status_line_v2.py 2>&1 | tail -1)
  echo "$(date -u +%H:%M:%S) $s" > auto_launch_und_v1.last
  if echo "$s" | grep -qE "audit_fail=True|n_fail=[1-9]|status=(failed|needs_diagnosis|failure_draining_inflight|stopped)"; then
    echo "$(date -u) SUP PROBLEM, und NOT launched: $s" >> auto_launch_und_v1.log; exit 1
  fi
  if echo "$s" | grep -qE "status=complete"; then break; fi
  sleep 60
done
if [ -e scheduler.lock ] || [ -e scheduler_status.json ]; then echo "$(date -u) lock/status exists, not launching" >> auto_launch_und_v1.log; exit 1; fi
$NP - <<'EOF' >> auto_launch_und_v1.log 2>&1 || exit 1
import json, time
S = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_train_capture_sup_20261007_r1/scheduler_status.json'
o = json.load(open(S)); h = o.get('other_hist') or {}
assert all(str(g) in h and h[str(g)] for g in (4, 6, 7)), 'sup other_hist missing'
seed = dict(status='seeded', other_hist={str(g): h[str(g)] for g in (4, 5, 6, 7) if str(g) in h}, retries={}, oom_requeued=0, seeded_from=S, seeded_at=time.time())
json.dump(seed, open('scheduler_status.json', 'x'))
print(time.strftime('%c'), 'seeded other_hist peaks (MiB):', {g: max(x[1] for x in v) for g, v in seed['other_hist'].items()})
EOF
echo "$(date -u) sup complete -> launching und route capture v1_1" >> auto_launch_und_v1.log
export PYTHONDONTWRITEBYTECODE=1
exec $PY run_und_capture_v1_1.py schedule --arms und_route > scheduler.log 2>&1
