#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
source_capture="$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816"
base="$runtime/objectnav_hm3d_v2/zplusm_rejection_policy_pilot_v45_20260816"
# The fixed first six entries are one bed/chair/plant/sofa/toilet/tv_monitor
# episode from six distinct HM3D-train scenes in the audited v43 selection.
index_ranges=(0-1 2-3 4-5)
policies=(
  reset_recent_pair
  retain_rejected_state
  reset_last_accepted_anchor
)

mkdir -p "$base"
pids=()
for policy_index in "${!policies[@]}"; do
  policy="${policies[$policy_index]}"
  exp="$base/$policy"
  mkdir -p "$exp"
  cp "$source_capture/train_selection30.json" "$exp/train_selection30.json"
  for shard in "${!index_ranges[@]}"; do
    indices="${index_ranges[$shard]}"
    gpu=$((3 + shard))
    mkdir -p "$exp/shard$shard"
    log="$exp/shard$shard/collector.log"
    OBJECTNAV_V43_EXP_ROOT="$exp" \
    OBJECTNAV_V43_REJECTION_STATE_POLICY="$policy" \
    OBJECTNAV_V43_EPISODE_COUNT=600 \
      bash "$code/scripts/run_online_candidate_collector_v43_h100.sh" \
        run "$gpu" "$indices" "$shard" 500 >"$log" 2>&1 &
    pids+=("$!")
    printf '%s gpu=%s pid=%s indices=%s\n' "$policy" "$gpu" "$!" "$indices"
  done
done

failure=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failure=1
  fi
done
if [[ "$failure" -ne 0 ]]; then
  printf 'one or more v45 reconstruction-policy pilots failed\n' >&2
  exit 2
fi

python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
for policy in "${policies[@]}"; do
  exp="$base/$policy"
  "$python" "$code/scripts/analyze_online_zplusm_runtime_v30.py" \
    --record "$exp" --policy mtu3d_baseline \
    --output "$exp/zplusm_quality.json"
  "$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
    --record "$exp" --output "$exp/zplusm_rejection_diagnostic.json" >/dev/null
done

"$python" "$code/scripts/compare_zplusm_rejection_policies_v45.py" \
  --root "$base" --output "$base/policy_comparison.json"

printf 'v45 reconstruction-policy pilot complete: %s\n' "$base"
