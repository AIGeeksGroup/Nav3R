#!/usr/bin/env bash
set -euo pipefail

parent_pid="${1:?usage: orchestrate_v30_control_pilots_h100.sh MAIN_ORCHESTRATOR_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
state="$runtime/orchestration_v30_20260816"
mkdir -p "$state"

while kill -0 "$parent_pid" 2>/dev/null; do
  printf '%s waiting for main v30 orchestrator %s\n' "$(date -Is)" "$parent_pid"
  sleep 30
done
if [[ ! -e "$state/stage1_pilots.pass" ]]; then
  printf '%s main v30 orchestrator ended without stage1_pilots.pass\n' "$(date -Is)" >&2
  exit 2
fi

v31_state="$runtime/orchestration_v31_20260816"
while [[ ! -f "$v31_state/objectnav_v31_pilot.pass" ]]; do
  printf '%s waiting for ObjectNav v31 two-episode pilot\n' "$(date -Is)"
  sleep 30
done

bash "$code/scripts/run_objectnav_point_control_pilot_v30_h100.sh" \
  >"$state/objectnav_point_control_pilot.log" 2>&1
touch "$state/objectnav_point_control_pilot.pass"

bash "$code/scripts/run_vlnce_point_control_pilot_v30_h100.sh" \
  >"$state/vlnce_point_control_pilot.log" 2>&1
touch "$state/vlnce_point_control_pilot.pass"
printf 'v30 two-task online point-control pilots: PASS\n'
