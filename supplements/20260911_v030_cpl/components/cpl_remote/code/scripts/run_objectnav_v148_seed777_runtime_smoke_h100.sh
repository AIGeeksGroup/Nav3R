#!/usr/bin/env bash
set -euo pipefail

# One-episode runtime smoke test after repairing the legacy fusion-scale
# metadata API.  This directory is deliberately separate from v144 and must
# never be included in efficacy statistics.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"

selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
manifest="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json"
smoke="$runtime/objectnav_hm3d_v2/v148_seed777_runtime_smoke_20260818"
output="$smoke/correct_seed777"
indices="1"

test -s "$selection"
test -s "$manifest"
adapter="$(jq -er '.adapter' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
adapter_sha="$(jq -er '.adapter_sha256' "$manifest")"
test -s "$adapter"
test -s "$task_adapter"
mkdir -p "$smoke/logs"

OBJECTNAV_V26_EVAL_SELECTION="$selection" \
OBJECTNAV_V26_EVAL_ROOT="$output" \
OBJECTNAV_V26_POINT_CONTROL=none \
OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
  bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
    nav3r_zplusm_mtu3d "$adapter" 6 "$indices" rollout \
    >"$smoke/logs/correct_seed777.log" 2>&1

mapfile -t records < <(find "$output" -type f -name 'records_*.jsonl' | sort)
[[ ${#records[@]} -eq 1 && -s "${records[0]}" ]]
"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
  --selection "$selection" --record "${records[0]}" --indices "$indices" \
  --expected-policy nav3r_zplusm_mtu3d --expected-control-mode none \
  --expected-adapter-kind candidate_local_v108 \
  --expected-adapter-sha256 "$adapter_sha" \
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --require-zplusm --output "$smoke/chain_audit.json"
"$python" "$code/scripts/audit_navigation_videos_v30.py" \
  --record "${records[0]}" --output "$smoke/video_audit.json"

jq -e '.status == "passed"' "$smoke/chain_audit.json" >/dev/null
jq -e '.status == "passed"' "$smoke/video_audit.json" >/dev/null
printf 'ObjectNav v148 seed777 one-episode runtime smoke: PASS\n'
