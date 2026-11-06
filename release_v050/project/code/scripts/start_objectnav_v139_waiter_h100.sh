#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
waiter="$root/code/scripts/wait_and_launch_objectnav_v139_seed42_h100.sh"
pid_file="$runtime/ptv3/objectnav_v139_seed42_waiter_20260818.pid"
stdout_log="$runtime/ptv3/objectnav_v139_seed42_waiter_stdout_20260818.log"

test -s "$waiter"
if [[ -s "$pid_file" ]] && kill -0 "$(<"$pid_file")" 2>/dev/null; then
  printf 'v139 seed42 waiter already running as pid %s\n' "$(<"$pid_file")"
  exit 0
fi

nohup bash "$waiter" >"$stdout_log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$pid_file"
printf 'launched v139 seed42 waiter as pid %s\n' "$pid"
