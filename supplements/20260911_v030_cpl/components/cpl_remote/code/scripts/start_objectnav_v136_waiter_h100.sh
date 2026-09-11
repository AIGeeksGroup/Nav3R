#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
waiter="$root/code/scripts/wait_and_launch_objectnav_v136_after_v128_h100.sh"
state="$root/runtime/ptv3/objectnav_v136_wait_after_v128_20260818"
mkdir -p "$state"
test -s "$waiter"

if [[ -s "$state/monitor.pid" ]] && kill -0 "$(<"$state/monitor.pid")" 2>/dev/null; then
  printf 'v136 waiter already running as pid %s\n' "$(<"$state/monitor.pid")"
  exit 0
fi

nohup bash "$waiter" >"$state/monitor.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$state/monitor.pid"
printf 'launched v136 waiter as pid %s\n' "$pid"
