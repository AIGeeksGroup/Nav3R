#!/bin/bash
# User 2026-10-08 "请尽量充分利用显存": (1) other-user peak window 7200 -> 1800 s in both schedulers' configs (operational
# parameter only; read every loop; not part of any record provenance); (2) launch the PTS2 capture NOW in parallel with e1p1
# (stop the wait-for-e1p1 auto-launcher first).  Log: OPS_LOG_20261008.txt in each package.
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
E=$R/publication/bare_redo_closedloop_e1p1_20261008_r1
P=$R/publication/bare_redo_train_capture_pts2_20261008_r1
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
set -e
for pair in "$E/package_config.json" "$P/package_config_v1_1.json"; do
  d=$(dirname "$pair")
  old=$(sha256sum "$pair" | cut -c1-16)
  python3 - "$pair" <<'EOF'
import json, sys
f = sys.argv[1]; c = json.load(open(f)); assert c['other_window_s'] == 7200, c['other_window_s']
c['other_window_s'] = 1800; c.setdefault('ops_changes', []).append('2026-10-08 other_window_s 7200 -> 1800 (user: maximize GPU memory use)')
json.dump(c, open(f, 'w'), indent=1)
EOF
  new=$(sha256sum "$pair" | cut -c1-16)
  echo "$(date -u) $(basename $pair): other_window_s 7200 -> 1800 (sha $old -> $new); user request to maximize GPU memory use; OOM risk accepted (OOM requeue of missing indices)" >> "$d/OPS_LOG_20261008.txt"
done
# stop the wait-for-e1p1 auto-launcher (our own process)
pkill -u "$(id -un)" -f auto_launch_pts2_v1.sh || true
cd "$P"
[ ! -e scheduler.lock ] && [ ! -e scheduler_status.json ] || { echo "pts2 lock/status exists"; exit 1; }
python3 - <<'EOF'
import json, time
E = '/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication/bare_redo_closedloop_e1p1_20261008_r1/scheduler_status.json'
h = json.load(open(E)).get('other_hist') or {}; now = time.time()
seed = {g: [x for x in h.get(g, []) if now - x[0] <= 1800] or [[now, 15000]] for g in ('4', '5', '6', '7')}
json.dump(dict(status='seeded', other_hist=seed, retries={}, oom_requeued=0, seeded_from=E, seeded_at=now), open('scheduler_status.json', 'x'))
print('pts2 seeded peaks (30 min window)', {g: max(x[1] for x in v) for g, v in seed.items()})
EOF
echo "$(date -u) PTS2 capture launched in parallel with e1p1 (user: maximize GPU memory use)" >> OPS_LOG_20261008.txt
export PYTHONDONTWRITEBYTECODE=1
(setsid nohup $PY run_pts2_capture_v1_1.py schedule --arms cap_pts2 > scheduler.log 2>&1 < /dev/null &)
echo done
