#!/usr/bin/env bash
set -euo pipefail

monitor_pid="${1:?usage: wait_and_train_ptv3_ranker_v43_smoke_h100.sh COLLECTION_MONITOR_PID}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
capture="${OBJECTNAV_V43_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816}"
output="$runtime/ptv3/objectnav_v43_candidate_token_ranker_smoke250_20260816/seed42"

while kill -0 "$monitor_pid" 2>/dev/null; do
  printf '%s waiting_for_collection_audit\n' "$(date --iso-8601=seconds)"
  sleep 60
done

# The launcher validates all four reports and fails closed before importing
# or training the ranker.
mkdir -p "$output"
OBJECTNAV_V43_CAPTURE_ROOT="$capture" \
OBJECTNAV_V43_RANKER_OUTPUT="$output" \
OBJECTNAV_V43_RANKER_STEPS=250 \
OBJECTNAV_V43_RANKER_SELECTION_INTERVAL=250 \
OBJECTNAV_V43_RANKER_MAX_DECISIONS_PER_SCENE=20 \
  bash "$root/code/scripts/run_train_ptv3_candidate_token_ranker_v43_h100.sh" \
    42 3
