#!/bin/bash
# User 2026-10-08: stop the redo closed loops NOW, keep the intermediate (completed) records.
# 1) STOP_REQUEST in both packages; 2) kill OUR scheduler + shard process groups (identified by package path, user gaomingju).
R=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814/runtime/publication
M=$R/bare_redo_closedloop_20261007_r1
E=$R/bare_redo_closedloop_e1p1_20261008_r1
ME=$(id -un)
for P in "$M" "$E"; do
  echo "user request 2026-10-08: stop immediately, keep completed records ($(date -u))" > "$P/STOP_REQUEST"
done
pids=$(ps -u "$ME" -o pid=,args= | grep -E "bare_redo_closedloop_20261007_r1|bare_redo_closedloop_e1p1_20261008_r1" | grep -v grep | grep -v stop_closedloops | awk '{print $1}')
pgids=$(for p in $pids; do ps -o pgid= -p $p 2>/dev/null; done | tr -d ' ' | sort -u)
echo "pids: $(echo $pids | wc -w)  pgids: $pgids"
for g in $pgids; do kill -TERM -- -$g 2>/dev/null; done
sleep 20
left=$(ps -u "$ME" -o pid=,args= | grep -E "bare_redo_closedloop_20261007_r1|bare_redo_closedloop_e1p1_20261008_r1" | grep -v grep | grep -v stop_closedloops | awk '{print $1}')
if [ -n "$left" ]; then
  lg=$(for p in $left; do ps -o pgid= -p $p 2>/dev/null; done | tr -d ' ' | sort -u)
  for g in $lg; do kill -KILL -- -$g 2>/dev/null; done
  sleep 5
fi
echo "remaining: $(ps -u "$ME" -o pid=,args= | grep -E 'bare_redo_closedloop_20261007_r1|bare_redo_closedloop_e1p1_20261008_r1' | grep -v grep | grep -v stop_closedloops | wc -l)"
rm -f "$M/scheduler.lock" "$E/scheduler.lock"
ls -d /dev/shm/nav3r_redo_closedloop* 2>/dev/null
