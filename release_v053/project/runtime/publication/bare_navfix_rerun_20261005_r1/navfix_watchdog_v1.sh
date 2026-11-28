#!/bin/bash
# navfix_watchdog_v1.sh = mh_watchdog_v1.sh (bare_p3mh_M5t09_half0_20261002_r1) with the habitat39 python; logic unchanged.
# Scheduler watchdog (2026-10-02): restart a drained scheduler automatically when EVERY failed shard died of a CUDA OOM
# (other users' memory spikes on the shared GPUs); any other failure (SIGABRT, Python error, audit failure) -> write
# WATCHDOG_ALERT and stop.  At most MAXR restarts.  Usage: mh_watchdog_v1.sh <package dir> <run_p1.py|run_capture.py> <arm> [MAXR]
PKG=$1; RUNNER=$2; ARM=$3; MAXR=${4:-12}
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime
PY=$R/physbench_envs/envs/physbench-objectnav-habitat39/bin/python
log() { echo "$(date -u +%FT%TZ) $*" >> $PKG/logs/watchdog.log; }
n=0
start() { cd $PKG && rm -f scheduler.lock && (setsid nohup $PY $RUNNER schedule --arms $ARM >> logs/schedule_watchdog.log 2>&1 </dev/null &); log "scheduler started (restart $n)"; }
running() { ps -u gaomingju -o args | grep -q "^$PY $RUNNER schedule --arms $ARM"; }
running || start
while true; do
  sleep 300
  [ -f $PKG/WATCHDOG_STOP ] && { log "stop file"; break; }
  running && continue
  st=$(python3 -c "import json; print(json.load(open('$PKG/scheduler_status.json'))['status'])" 2>/dev/null)
  if [ "$st" = "complete" ]; then log "complete"; break; fi
  # classify the failed shards of the last scheduler instance
  verdict=$(python3 - <<PY
import json, glob, os
s = json.load(open('$PKG/scheduler_status.json')); bad = [j['tag'] for j in s['jobs'] if j.get('exit_code') not in (0, None)]
kinds = []
for t in bad:
    txt = ''
    for f in glob.glob('$PKG/runs/%s/**/*.worker.stderr.log' % t, recursive=True) + ['$PKG/runs/%s/navigation.log' % t]:
        try: txt += open(f, errors='ignore').read()[-20000:]
        except Exception: pass
    kinds.append('oom' if ('OutOfMemoryError' in txt or 'CUDA out of memory' in txt) else 'other')
print('restart' if kinds and all(k == 'oom' for k in kinds) else ('alert:' + ','.join(t for t, k in zip(bad, kinds) if k != 'oom') if bad else 'alert:no_failed_shards_status_' + s['status']))
PY
)
  if [ "$verdict" = "restart" ] && [ $n -lt $MAXR ]; then n=$((n+1)); log "OOM-only failure -> restart"; start
  else log "STOP: $verdict (restarts so far $n)"; echo "$verdict" > $PKG/WATCHDOG_ALERT; break; fi
done
