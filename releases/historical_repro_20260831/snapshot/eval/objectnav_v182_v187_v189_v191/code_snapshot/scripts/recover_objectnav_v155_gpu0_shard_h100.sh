#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v154_v142_fresh66_24scene_20260819/selection.json"
manifest="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json"
experiment="$runtime/objectnav_hm3d_v2/v155_v142_fresh66_24scene_20260819"
physical_gpu="${OBJECTNAV_V155_RECOVERY_GPU:-4}"
indices=0-8
canonical_shard=gpu0
export PYTHONPATH="$code"

for file in "$selection" "$manifest"; do test -s "$file"; done
jq -e '
  .schema == "nav3r-hm3d-objectnav-selection/v6-heldout-model" and
  .split == "val" and .episode_count == 66 and
  .unique_scene_count == 24 and
  .development_scene_overlap_count == 0 and
  .selection_sha256 == "0ed142f406ec864d933938da24a35b18ab999e677393545a10251edbe1b2784b"
' "$selection" >/dev/null

adapter="$(jq -er '.adapter' "$manifest")"
adapter_sha="$(jq -er '.adapter_sha256' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
task_adapter_sha="$(jq -er '.shared_task_adapter_sha256' "$manifest")"
[[ "$(sha256sum "$adapter" | awk '{print $1}')" == "$adapter_sha" ]]
[[ "$(sha256sum "$task_adapter" | awk '{print $1}')" == "$task_adapter_sha" ]]

mkdir -p "$experiment/logs" "$experiment/quarantine"

quarantine_partial_output() {
  local condition="$1" output="$experiment/$condition/$canonical_shard"
  [[ -d "$output" ]] || return 0
  mapfile -t records < <(find "$output" -type f -name 'records_*.jsonl' | sort)
  if [[ ${#records[@]} -eq 1 && "$(wc -l <"${records[0]}")" -eq 9 ]]; then
    return 0
  fi
  local stamp destination
  stamp="$(date -u +%Y%m%dT%H%M%SZ)"
  destination="$experiment/quarantine/${condition}_${canonical_shard}_partial_${stamp}"
  [[ ! -e "$destination" ]]
  mv -- "$output" "$destination"
  printf 'quarantined incomplete output: %s\n' "$destination"
}

run_condition() {
  local condition="$1" policy control output
  case "$condition" in
    baseline) policy=mtu3d_baseline; control=none ;;
    correct) policy=nav3r_zplusm_mtu3d; control=none ;;
    post_ptv3_coordinate_shuffle)
      policy=nav3r_zplusm_mtu3d; control=coordinate_shuffle ;;
    *) printf 'unknown recovery condition: %s\n' "$condition" >&2; return 2 ;;
  esac
  output="$experiment/$condition/$canonical_shard"
  quarantine_partial_output "$condition"
  mapfile -t existing < <(find "$output" -type f -name 'records_*.jsonl' 2>/dev/null | sort)
  if [[ ${#existing[@]} -eq 1 && "$(wc -l <"${existing[0]}")" -eq 9 ]]; then
    "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      --record "${existing[0]}" \
      --output "$output/recovery_reuse_video_audit.json" >/dev/null
    printf 'reuse complete %s %s\n' "$condition" "$canonical_shard"
    return
  fi
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$output" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$physical_gpu" "$indices" rollout
  mapfile -t records < <(find "$output" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 1 ]]
  [[ "$(wc -l <"${records[0]}")" -eq 9 ]]
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" \
    --output "$output/recovery_video_audit.json" >/dev/null
}

for condition in baseline correct post_ptv3_coordinate_shuffle; do
  run_condition "$condition" \
    >"$experiment/logs/recovery_${condition}_${canonical_shard}_physical_gpu${physical_gpu}.log" 2>&1
done

printf 'ObjectNav v155 canonical gpu0 shard recovered on physical GPU %s: PASS\n' "$physical_gpu"
