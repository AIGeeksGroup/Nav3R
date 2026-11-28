#!/bin/bash
# After the failure drain of the train inflow capture (OOM on GPU 7, chunk042), restart the scheduler (pending chunks +
# the failed chunk's missing episodes) with caps 6:2 7:4, then the replay driver v2 (2 processes on GPU 7).
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
K=$R/publication/bare_memhorizon_inflow_20261001_r1; A=$R/publication/bare_memhorizon_20261001_r1
PY=$R/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> $K/logs/restart_v1.log; }
log "waiting for the drain"
while [ -e $K/scheduler.lock ] || pgrep -f "[r]un_capture.py schedule" > /dev/null; do sleep 60; done
log "drain finished: $(python3 -c "import json; s=json.load(open('$K/scheduler_status.json')); print(s['status'], s.get('completed'))")"
python3 - <<PY
import json
p = '$K/package_config.json'; c = json.load(open(p)); c.setdefault('config_history', []).append(dict(t='restart_v1', old_caps=c['max_point_jobs_per_gpu'], reason='OOM on GPU 7 (replay co-located with 5 capture jobs)'))
c['max_point_jobs_per_gpu'] = {'4': 0, '5': 0, '6': 2, '7': 4}; json.dump(c, open(p, 'w'), indent=2)
PY
cd $K && (setsid nohup $PY run_capture.py schedule --arms inflow_train > logs/schedule_restart_v1.log 2>&1 </dev/null &)
log "scheduler restarted with caps 6:2 7:4"
sleep 120
(setsid nohup env G=7 N=2 $A/mh_replay_driver_v2.sh > /dev/null 2>&1 </dev/null &)
log "replay driver v2 started (N=2, GPU 7)"
