#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
pilot="$runtime/objectnav_hm3d_v2/zplusm_rotation_reset_pilot_v47_20260817/policy_comparison.json"
source_capture="$runtime/objectnav_hm3d_v2/online_candidate_v43_mtu3d_official600_15way_20260816"
base="$runtime/objectnav_hm3d_v2/zplusm_rotation_reset_expanded60_v48_20260817"
ranges=(
  0-3 4-7 8-11 12-15 16-19
  20-23 24-27 28-31 32-35 36-39
  40-43 44-47 48-51 52-55 56-59
)

python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
policy="$($python - "$pilot" <<'PY'
import json, sys
value = json.load(open(sys.argv[1], encoding="utf-8"))
if value.get("status") != "pass":
    raise SystemExit("v47 six-scene pilot did not pass")
policy = value.get("selected_policy")
if policy != "reset_before_rotation_after_rejection":
    raise SystemExit(f"unexpected selected v47 policy: {policy}")
print(policy)
PY
)"

mkdir -p "$base"
cp "$source_capture/train_selection30.json" "$base/train_selection30.json"
pids=()
for shard in "${!ranges[@]}"; do
  gpu=$((3 + shard % 5))
  output="$base/shard$shard"
  mkdir -p "$output"
  OBJECTNAV_V43_EXP_ROOT="$base" \
  OBJECTNAV_V43_REJECTION_STATE_POLICY="$policy" \
  OBJECTNAV_V43_EPISODE_COUNT=600 \
    bash "$code/scripts/run_online_candidate_collector_v43_h100.sh" \
      run "$gpu" "${ranges[$shard]}" "$shard" 500 \
      >"$output/collector.log" 2>&1 &
  pids+=("$!")
  printf 'shard=%s gpu=%s indices=%s pid=%s\n' \
    "$shard" "$gpu" "${ranges[$shard]}" "$!"
done

failure=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    failure=1
  fi
done
if [[ "$failure" -ne 0 ]]; then
  printf 'one or more v48 expanded pilots failed\n' >&2
  exit 2
fi

"$python" "$code/scripts/analyze_online_zplusm_runtime_v30.py" \
  --record "$base" --policy mtu3d_baseline \
  --output "$base/zplusm_quality.json"
"$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$base" --output "$base/zplusm_rejection_diagnostic.json" >/dev/null
"$python" "$code/scripts/audit_zplusm_rotation_reset_expanded_v48.py" \
  --root "$base" --selection "$base/train_selection30.json" \
  --output "$base/expanded60_audit.json"

printf 'v48 expanded reconstruction audit complete: %s\n' "$base"
