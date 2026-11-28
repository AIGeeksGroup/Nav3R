#!/bin/bash
# Restore PTS2 caps 3/0/3/3 -> 10/0/10/10 once the e1p1 loop has stopped (STOP_REQUEST present and no scheduler lock).
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication
E=$R/bare_redo_closedloop_e1p1_20261008_r1
P=$R/bare_redo_train_capture_pts2_20261008_r1
while true; do
  if [ -e "$E/STOP_REQUEST" ] && [ ! -e "$E/scheduler.lock" ]; then break; fi
  sleep 120
done
cd "$P" || exit 1
old=$(sha256sum package_config_v1_1.json | cut -c1-16)
python3 - <<'EOF'
import json
f = 'package_config_v1_1.json'; c = json.load(open(f))
c['max_point_jobs_per_gpu'] = {'4': 10, '5': 0, '6': 10, '7': 10}
c.setdefault('ops_changes', []).append('2026-10-08 caps restored to 10/0/10/10 after the e1p1 loop stopped')
json.dump(c, open(f, 'w'), indent=1)
EOF
echo "$(date -u) caps restored 3/0/3/3 -> 10/0/10/10 (sha $old -> $(sha256sum package_config_v1_1.json | cut -c1-16)) after e1p1 stopped" >> OPS_LOG_20261008.txt
