#!/bin/bash
# Launch the REDO closed loop (v1_1 scheduler) with the scheduler's other-user GPU history SEEDED from the running UND
# scheduler (und view: used - und shards = other user + everything else), review-redo RISK-1 lesson.
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
L=$R/publication/bare_redo_closedloop_20261007_r1
U=$R/publication/bare_redo_und_route_20261007_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
cd "$L" || exit 1
if [ -e scheduler.lock ] || [ -e scheduler_status.json ]; then echo "lock/status exists, not launching"; exit 1; fi
python3 - <<'EOF' || exit 1
import json, time
U = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_und_route_20261007_r1/scheduler_status.json'
o = json.load(open(U)); h = o.get('other_hist') or {}
assert all(str(g) in h and h[str(g)] for g in (4, 6, 7)), 'und other_hist missing'
seed = dict(status='seeded', other_hist={str(g): h[str(g)] for g in (4, 5, 6, 7) if str(g) in h}, retries={}, oom_requeued=0, seeded_from=U, seeded_at=time.time())
json.dump(seed, open('scheduler_status.json', 'x'))
print(time.strftime('%c'), 'seeded other_hist peaks (MiB):', {g: max(x[1] for x in v) for g, v in seed['other_hist'].items()})
EOF
export PYTHONDONTWRITEBYTECODE=1
(setsid nohup $PY run_redo_closedloop_v1_1.py schedule > scheduler.log 2>&1 < /dev/null &)
echo launched
