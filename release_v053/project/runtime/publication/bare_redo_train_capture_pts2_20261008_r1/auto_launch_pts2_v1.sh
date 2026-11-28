#!/bin/bash
# Launch the PTS2 v1_1 train capture once the e1p1 closed loop has stopped (count rule reached, scheduler exited).
# Seeds the PTS2 scheduler's other-user history from the e1p1 scheduler's last-2h other_hist. Log: auto_launch_pts2_v1.log
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
P=$R/publication/bare_redo_train_capture_pts2_20261008_r1
E=$R/publication/bare_redo_closedloop_e1p1_20261008_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd "$P" || exit 1
while true; do
  if [ -e "$E/STOP_REQUEST" ] && [ ! -e "$E/scheduler.lock" ]; then break; fi
  st=$(python3 -c "import json;print(json.load(open('$E/scheduler_status.json')).get('status'))" 2>/dev/null)
  case "$st" in failure*|needs_diagnosis) echo "$(date -u) e1p1 status $st -> not launching" >> auto_launch_pts2_v1.log; exit 1;; esac
  sleep 120
done
[ ! -e scheduler.lock ] && [ ! -e scheduler_status.json ] || { echo "$(date -u) pts2 lock/status exists" >> auto_launch_pts2_v1.log; exit 1; }
python3 - <<'EOF' >> auto_launch_pts2_v1.log 2>&1 || exit 1
import json, time
E = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_closedloop_e1p1_20261008_r1/scheduler_status.json'
h = json.load(open(E)).get('other_hist') or {}
now = time.time()
seed = {g: [x for x in h.get(g, []) if now - x[0] <= 7200] or [[now, 15000]] for g in ('4', '5', '6', '7')}
json.dump(dict(status='seeded', other_hist=seed, retries={}, oom_requeued=0, seeded_from=E, seeded_at=now), open('scheduler_status.json', 'x'))
print(time.strftime('%c'), 'seeded peaks', {g: max(x[1] for x in v) for g, v in seed.items()})
EOF
echo "$(date -u) e1p1 stopped -> launching PTS2 capture" >> auto_launch_pts2_v1.log
export PYTHONDONTWRITEBYTECODE=1
exec $PY run_pts2_capture_v1_1.py schedule --arms cap_pts2 > scheduler.log 2>&1
