#!/bin/bash
# User decision 2026-10-08: resume the main redo closed loop (all 3 arms to 1000) AND launch the e1p1 arm.
# Both schedulers get a CONSERVATIVE synthetic other-user history seed (current-time entries: g4 30000, g6 15000, g7 15000
# MiB; expires after the 2 h window) because the main scheduler's stored history is stale (> 2 h) -- review-redo RISK-1.
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
M=$R/publication/bare_redo_closedloop_20261007_r1
E=$R/publication/bare_redo_closedloop_e1p1_20261008_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
set -e
[ ! -e "$M/scheduler.lock" ] && [ ! -e "$E/scheduler.lock" ] || { echo "a scheduler lock exists"; exit 1; }
[ ! -e "$E/scheduler_status.json" ] || { echo "e1p1 status exists"; exit 1; }
python3 - <<'EOF'
import json, time
M = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_closedloop_20261007_r1/scheduler_status.json'
E = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_closedloop_e1p1_20261008_r1/scheduler_status.json'
now = time.time(); seed = {'4': [[now, 30000]], '5': [[now, 0]], '6': [[now, 15000]], '7': [[now, 15000]]}
m = json.load(open(M)); old = m.get('other_hist') or {}
m['other_hist'] = {g: [x for x in old.get(g, []) if now - x[0] <= 7200] + v for g, v in seed.items()}
m['resume_seed'] = dict(at=now, note='synthetic conservative seed g4 30000 / g6 15000 / g7 15000 MiB; user resume 2026-10-08')
json.dump(m, open(M, 'w'))
json.dump(dict(status='seeded', other_hist=seed, retries={}, oom_requeued=0, seeded_at=now,
               note='synthetic conservative seed g4 30000 / g6 15000 / g7 15000 MiB'), open(E, 'x'))
print('seeded both', seed)
EOF
mv "$M/STOP_REQUEST" "$M/STOP_REQUEST.resumed_$(date -u +%Y%m%dT%H%M%SZ)"
export PYTHONDONTWRITEBYTECODE=1
(cd "$M" && setsid nohup $PY run_redo_closedloop_v1_1.py schedule > scheduler_resume.log 2>&1 < /dev/null &)
sleep 20
(cd "$E" && setsid nohup $PY run_redo_closedloop_e1p1_v1.py schedule > scheduler.log 2>&1 < /dev/null &)
echo launched both
