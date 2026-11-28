#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
output="${OBJECTNAV_V75_OUTPUT:-$runtime/objectnav_hm3d_v2/v75_baseline_dev12_20260817}"
rollout="$output/rollout"
indices="0,1,2,3,4,5,6,7,8,9,10,11"
gpu="${OBJECTNAV_V75_GPU:-4}"

for file in "$selection" "$partition" "$placeholder"; do test -s "$file"; done
[[ "$(jq -er '.episodes | length' "$selection")" -eq 12 ]]
[[ "$(jq -er '[.episodes[].scene_id] | unique | length' "$selection")" -eq 12 ]]
[[ "$(jq -er '.status' "$partition")" == pass ]]

mkdir -p "$output"
OBJECTNAV_V26_EVAL_SELECTION="$selection" \
OBJECTNAV_V26_EVAL_ROOT="$rollout" \
OBJECTNAV_V26_POINT_CONTROL=none \
  bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
    mtu3d_baseline "$placeholder" "$gpu" "$indices" rollout \
    >"$output/rollout.log" 2>&1

mapfile -t records < <(find "$rollout" -type f -name 'records_*.jsonl' | sort)
[[ ${#records[@]} -eq 1 && -s "${records[0]}" ]]
"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
  --selection "$selection" --record "${records[0]}" --indices "$indices" \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --output "$output/chain_audit.json"
"$python" "$code/scripts/audit_navigation_videos_v30.py" \
  --record "${records[0]}" --output "$output/video_audit.json"
"$python" "$code/scripts/audit_objectnav_baseline_runtime_sanity_v65.py" \
  --record "${records[0]}" --expected-episode-count 12 \
  --output "$output/runtime_sanity.json"
"$python" "$code/scripts/summarize_objectnav_dual_threshold_v75.py" \
  --selection "$selection" --record "${records[0]}" --indices "$indices" \
  --output "$output/dual_threshold_summary.json"
touch "$output/pass"
printf 'ObjectNav v75 frozen-MTU3D baseline dev12: PASS\n'
