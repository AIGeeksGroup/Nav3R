#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
source_selection="${OBJECTNAV_V43_SOURCE_SELECTION:-$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_20260816/train_selection30.json}"
capture="${OBJECTNAV_V43_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816}"
ranges=(
  0-39 40-79 80-119
  120-159 160-199 200-239
  240-279 280-319 320-359
  360-399 400-439 440-479
  480-519 520-559 560-599
)

mkdir -p "$capture"
if [[ ! -s "$capture/train_selection30.json" ]]; then
  cp "$source_selection" "$capture/train_selection30.json"
fi
python3 - "$capture/train_selection30.json" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
assert value["split"] == "train"
assert value["episode_count"] == 600
assert len(value["episodes"]) == 600
assert len({row["identity_sha256"] for row in value["episodes"]}) == 600
PY

pids=()
for shard in "${!ranges[@]}"; do
  gpu=$((3 + shard % 5))
  output="$capture/shard$shard"
  mkdir -p "$output"
  nohup env OBJECTNAV_V43_EXP_ROOT="$capture" \
    bash "$root/code/scripts/run_online_candidate_collector_v43_h100.sh" \
      run "$gpu" "${ranges[$shard]}" "$shard" 500 \
      > "$output/run.log" 2>&1 &
  pids+=("$!")
  printf 'shard=%s gpu=%s indices=%s pid=%s\n' \
    "$shard" "$gpu" "${ranges[$shard]}" "${pids[-1]}"
done
printf '%s\n' "${pids[@]}" > "$capture/collector_pids.txt"

nohup env \
  OBJECTNAV_V43_CAPTURE_ROOT="$capture" \
  OBJECTNAV_V43_SHARD_COUNT=15 \
  OBJECTNAV_V43_EXPECTED_PER_SHARD=40 \
  OBJECTNAV_V43_EXPECTED_TOTAL=600 \
  bash "$root/code/scripts/wait_and_postprocess_objectnav_v43_h100.sh" \
    "${pids[@]}" > "$capture/completion_monitor.log" 2>&1 &
printf 'completion_monitor_pid=%s\n' "$!"
