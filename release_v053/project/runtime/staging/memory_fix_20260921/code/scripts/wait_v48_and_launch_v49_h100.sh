#!/usr/bin/env bash
set -euo pipefail

v48_pid="${1:?usage: wait_v48_and_launch_v49_h100.sh V48_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
audit="$runtime/objectnav_hm3d_v2/zplusm_rotation_reset_expanded60_v48_20260817/expanded60_audit.json"

while kill -0 "$v48_pid" 2>/dev/null; do
  printf '%s waiting_for_v48_expanded_audit\n' "$(date --iso-8601=seconds)"
  sleep 60
done
test -s "$audit"
bash "$root/code/scripts/launch_objectnav_v49_collection_15way_h100.sh"
