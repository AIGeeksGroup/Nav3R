#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
state="$runtime/orchestration/objectnav_v149_seed777_remaining10_20260818"
mkdir -p "$state"

if [[ -s "$state/pid" ]] && kill -0 "$(<"$state/pid")" 2>/dev/null; then
  printf 'v149 remaining-10 already running as pid %s\n' "$(<"$state/pid")"
  exit 0
fi

nohup bash "$code/scripts/run_objectnav_v147_seed777_remaining10_and_gate_h100.sh" \
  >"$state/run.log" 2>&1 < /dev/null &
pid=$!
printf '%s\n' "$pid" >"$state/pid"
printf 'launched v149 seed777 remaining-10 as pid %s\n' "$pid"
