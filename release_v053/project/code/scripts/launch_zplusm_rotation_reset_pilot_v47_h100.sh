#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
source_capture="$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816"
reference="$runtime/objectnav_hm3d_v2/zplusm_rejection_policy_pilot_v45_20260816/reset_recent_pair"
base="$runtime/objectnav_hm3d_v2/zplusm_rotation_reset_pilot_v47_20260817"
exp="$base/reset_before_rotation_after_rejection"
# Predeclared train-only pilot: same six episode identities and frozen baseline
# trajectories as v45/v46.  Policy selection never reads navigation outcomes.
index_ranges=(0-1 2-3 4-5)
gpus=(6 7 6)

mkdir -p "$exp"
cp "$source_capture/train_selection30.json" "$exp/train_selection30.json"
pids=()
for shard in "${!index_ranges[@]}"; do
  indices="${index_ranges[$shard]}"
  gpu="${gpus[$shard]}"
  mkdir -p "$exp/shard$shard"
  log="$exp/shard$shard/collector.log"
  OBJECTNAV_V43_EXP_ROOT="$exp" \
  OBJECTNAV_V43_REJECTION_STATE_POLICY=reset_before_rotation_after_rejection \
  OBJECTNAV_V43_EPISODE_COUNT=600 \
    bash "$code/scripts/run_online_candidate_collector_v43_h100.sh" \
      run "$gpu" "$indices" "$shard" 500 >"$log" 2>&1 &
  pids+=("$!")
  printf 'reset_before_rotation_after_rejection gpu=%s pid=%s indices=%s\n' \
    "$gpu" "$!" "$indices"
done

failure=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failure=1
  fi
done
if [[ "$failure" -ne 0 ]]; then
  printf 'one or more v47 rotation-reset pilots failed\n' >&2
  exit 2
fi

python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
"$python" "$code/scripts/analyze_online_zplusm_runtime_v30.py" \
  --record "$exp" --policy mtu3d_baseline \
  --output "$exp/zplusm_quality.json"
"$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$exp" --output "$exp/zplusm_rejection_diagnostic.json" >/dev/null
"$python" "$code/scripts/compare_zplusm_rotation_reset_policy_v47.py" \
  --reference-root "$reference" --rotation-root "$exp" \
  --output "$base/policy_comparison.json"

printf 'v47 rotation-reset reconstruction pilot complete: %s\n' "$base"
