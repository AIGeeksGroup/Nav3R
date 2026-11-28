#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
dev="$runtime/objectnav_hm3d_v2/v144_seed777_two_scene_pilot_20260818"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
manifest="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json"
pilot="$dev/baseline/rollout"
quarantine="$dev/quarantine/v150_baseline_rollout_overwritten_video"
repair_log="$dev/logs/v150_baseline_video_repair.log"
export PYTHONPATH="$code"

test -s "$selection"
test -s "$manifest"
adapter="$(jq -er '.adapter' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
test -s "$adapter"
test -s "$task_adapter"

if pgrep -f "$code/scripts/run_mtu3d_objectnav_ab.py" >/dev/null; then
  printf 'refusing artifact repair while an ObjectNav rollout is active\n' >&2
  exit 2
fi
if [[ -d "$pilot" && ! -e "$quarantine" ]]; then
  mkdir -p "$(dirname "$quarantine")"
  mv "$pilot" "$quarantine"
elif [[ -d "$pilot" && -e "$quarantine" ]]; then
  printf 'both active and quarantined pilot directories exist\n' >&2
  exit 2
elif [[ ! -d "$pilot" && ! -d "$quarantine" ]]; then
  printf 'no preserved pilot rollout is available for comparison\n' >&2
  exit 2
fi

mapfile -t preserved_records < <(
  find "$quarantine" -type f -name 'records_mtu3d_baseline_*.jsonl' | sort
)
[[ ${#preserved_records[@]} -eq 1 ]]
[[ "$(wc -l <"${preserved_records[0]}")" -eq 2 ]]

if [[ ! -d "$pilot" ]]; then
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$dev/baseline" \
  OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      mtu3d_baseline "$adapter" 2 0,1 rollout >"$repair_log" 2>&1
fi

mapfile -t replay_records < <(
  find "$pilot" -type f -name 'records_mtu3d_baseline_*.jsonl' | sort
)
[[ ${#replay_records[@]} -eq 1 ]]
[[ "$(wc -l <"${replay_records[0]}")" -eq 2 ]]

"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
  --selection "$selection" --record "${replay_records[0]}" --indices 0,1 \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --output "$dev/baseline_chain_audit.json" >/dev/null
"$python" "$code/scripts/audit_navigation_videos_v30.py" \
  --record "${replay_records[0]}" \
  --output "$dev/baseline_videos_audit.json" >/dev/null
"$python" "$code/scripts/audit_objectnav_baseline_runtime_sanity_v65.py" \
  --record "${replay_records[0]}" --expected-episode-count 2 \
  --output "$dev/baseline_runtime_sanity_v65.json" >/dev/null
"$python" "$code/scripts/compare_objectnav_rollout_replay_v150.py" \
  --preserved "${preserved_records[0]}" --replay "${replay_records[0]}" \
  --output "$dev/v150_baseline_rollout_replay_comparison.json" >/dev/null

# All models, thresholds, selections and completed remaining-10 records remain
# frozen.  Re-enter v147 only to revalidate every video and finish its
# predeclared causal/navigation analyses and efficacy gate.
exec bash "$code/scripts/run_objectnav_v147_seed777_remaining10_and_gate_h100.sh"
