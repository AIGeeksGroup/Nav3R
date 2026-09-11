#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
expanded="$runtime/objectnav_hm3d_v2/zplusm_rotation_reset_expanded60_v48_20260817/expanded60_audit.json"
source_selection="$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816/train_selection30.json"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
ranges=(
  0-39 40-79 80-119
  120-159 160-199 200-239
  240-279 280-319 320-359
  360-399 400-439 440-479
  480-519 520-559 560-599
)

python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
"$python" - "$expanded" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("status") != "pass":
    raise SystemExit("v48 fixed 60-episode reconstruction audit did not pass")
if float(value.get("acceptance_rate", 0.0)) < 0.90:
    raise SystemExit("v48 reconstruction acceptance is below 90%")
PY

mkdir -p "$capture"
cp "$source_selection" "$capture/train_selection30.json"
pids=()
for shard in "${!ranges[@]}"; do
  gpu=$((3 + shard % 5))
  output="$capture/shard$shard"
  mkdir -p "$output"
  OBJECTNAV_V43_EXP_ROOT="$capture" \
  OBJECTNAV_V43_REJECTION_STATE_POLICY=reset_before_rotation_after_rejection \
  OBJECTNAV_V43_EPISODE_COUNT=600 \
    bash "$root/code/scripts/run_online_candidate_collector_v43_h100.sh" \
      run "$gpu" "${ranges[$shard]}" "$shard" 500 \
      >"$output/collector.log" 2>&1 &
  pids+=("$!")
  printf 'shard=%s gpu=%s indices=%s pid=%s\n' \
    "$shard" "$gpu" "${ranges[$shard]}" "$!"
done
printf '%s\n' "${pids[@]}" >"$capture/collector_pids.txt"

OBJECTNAV_V43_CAPTURE_ROOT="$capture" \
OBJECTNAV_V43_SHARD_COUNT=15 \
OBJECTNAV_V43_EXPECTED_PER_SHARD=40 \
OBJECTNAV_V43_EXPECTED_TOTAL=600 \
  nohup bash "$root/code/scripts/wait_and_postprocess_objectnav_v43_h100.sh" \
    "${pids[@]}" >"$capture/completion_monitor.log" 2>&1 &
monitor_pid="$!"
printf '%s\n' "$monitor_pid" >"$capture/completion_monitor_pid.txt"
printf 'completion_monitor_pid=%s\n' "$monitor_pid"

nohup bash "$root/code/scripts/wait_and_train_ptv3_ranker_v49_smoke_h100.sh" \
  "$monitor_pid" >"$capture/ranker_smoke_wait.log" 2>&1 &
printf 'ranker_smoke_watcher_pid=%s\n' "$!"
