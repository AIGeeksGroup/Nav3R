#!/usr/bin/env bash
set -euo pipefail

if [[ "$#" -lt 1 ]]; then
  printf 'usage: wait_and_postprocess_objectnav_v43_h100.sh PID [PID ...]\n' >&2
  exit 2
fi

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
capture="${OBJECTNAV_V43_CAPTURE_ROOT:-$root/runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_20260816}"
pids=("$@")

while true; do
  running=0
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      running=$((running + 1))
    fi
  done
  printf '%s running_collectors=%s\n' "$(date --iso-8601=seconds)" "$running"
  if [[ "$running" -eq 0 ]]; then
    break
  fi
  sleep 60
done

OBJECTNAV_V43_CAPTURE_ROOT="$capture" \
  bash "$root/code/scripts/postprocess_objectnav_candidate_v43_h100.sh"
