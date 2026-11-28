#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v154_v142_fresh66_24scene_20260819/selection.json"
manifest="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json"
experiment="${OBJECTNAV_V155_ROOT:-$runtime/objectnav_hm3d_v2/v155_v142_fresh66_24scene_20260819}"
export PYTHONPATH="$code"

for file in "$selection" "$manifest"; do test -s "$file"; done
jq -e '
  .schema == "nav3r-hm3d-objectnav-selection/v6-heldout-model" and
  .split == "val" and .episode_count == 66 and
  .unique_scene_count == 24 and
  .development_scene_overlap_count == 0 and
  (.category_counts | to_entries | all(.value == 11)) and
  .selection_sha256 == "0ed142f406ec864d933938da24a35b18ab999e677393545a10251edbe1b2784b"
' "$selection" >/dev/null
jq -e '
  .fusion_variant == "v108_calibrated_confidence" and
  .formal_navigation_evaluation_eligible == true and
  .ranker_source_acceptance.coordinate_specificity_user_approved_override == true and
  (.adapter_sha256 | length) == 64 and
  (.shared_task_adapter_sha256 | length) == 64
' "$manifest" >/dev/null

adapter="$(jq -er '.adapter' "$manifest")"
adapter_sha="$(jq -er '.adapter_sha256' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
task_adapter_sha="$(jq -er '.shared_task_adapter_sha256' "$manifest")"
test -s "$adapter"
test -s "$task_adapter"
[[ "$(sha256sum "$adapter" | awk '{print $1}')" == "$adapter_sha" ]]
[[ "$(sha256sum "$task_adapter" | awk '{print $1}')" == "$task_adapter_sha" ]]

mkdir -p "$experiment/logs"
gpus=(0 1 2 3 4 5 6 7)
ranges=(0-8 9-16 17-24 25-32 33-40 41-48 49-56 57-65)

run_condition() {
  local condition="$1" gpu="$2" indices="$3"
  local policy control
  case "$condition" in
    baseline) policy=mtu3d_baseline; control=none ;;
    correct) policy=nav3r_zplusm_mtu3d; control=none ;;
    post_ptv3_coordinate_shuffle)
      policy=nav3r_zplusm_mtu3d; control=coordinate_shuffle ;;
    *) printf 'unknown v155 condition: %s\n' "$condition" >&2; return 2 ;;
  esac
  local output="$experiment/$condition/gpu${gpu}"
  local expected_count
  if [[ "$indices" == *-* ]]; then
    expected_count=$(( ${indices#*-} - ${indices%-*} + 1 ))
  else
    expected_count=1
  fi
  mapfile -t existing < <(find "$output" -type f -name 'records_*.jsonl' 2>/dev/null | sort)
  if [[ ${#existing[@]} -eq 1 && "$(wc -l <"${existing[0]}")" -eq "$expected_count" ]]; then
    if "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      --record "${existing[0]}" \
      --output "$output/reuse_video_audit.json" >/dev/null 2>&1; then
      printf 'reuse complete %s gpu=%s indices=%s\n' "$condition" "$gpu" "$indices"
      return
    fi
  fi
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$output" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout
}

run_gpu_panel() {
  local gpu="$1" indices="$2"
  local order
  case $((gpu % 3)) in
    0) order="baseline correct post_ptv3_coordinate_shuffle" ;;
    1) order="correct post_ptv3_coordinate_shuffle baseline" ;;
    2) order="post_ptv3_coordinate_shuffle baseline correct" ;;
  esac
  for condition in $order; do
    run_condition "$condition" "$gpu" "$indices" \
      >"$experiment/logs/${condition}_gpu${gpu}.log" 2>&1
  done
}

pids=()
for slot in "${!gpus[@]}"; do
  run_gpu_panel "${gpus[$slot]}" "${ranges[$slot]}" &
  pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
[[ "$failed" -eq 0 ]]

for condition in baseline correct post_ptv3_coordinate_shuffle; do
  mapfile -t records < <(find "$experiment/$condition" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 8 ]]
  if [[ "$condition" == baseline ]]; then
    expected_policy=mtu3d_baseline
    expected_control=none
  elif [[ "$condition" == correct ]]; then
    expected_policy=nav3r_zplusm_mtu3d
    expected_control=none
  else
    expected_policy=nav3r_zplusm_mtu3d
    expected_control=coordinate_shuffle
  fi
  audit_args=(
    --selection "$selection" --indices 0-65
    --expected-policy "$expected_policy"
    --expected-control-mode "$expected_control"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$experiment/${condition}_chain_audit.json"
  )
  video_args=()
  if [[ "$condition" != baseline ]]; then
    audit_args+=(
      --require-zplusm --expected-adapter-kind candidate_local_v108
      --expected-adapter-sha256 "$adapter_sha"
    )
  fi
  for record in "${records[@]}"; do
    audit_args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "$experiment/${condition}_video_audit.json"
  "$python" "$code/scripts/summarize_objectnav_dual_threshold_v75.py" \
    --selection "$selection" --indices "$(seq -s, 0 65)" \
    "${video_args[@]}" \
    --output "$experiment/${condition}_dual_threshold_summary.json"
done

printf 'ObjectNav v155 frozen-v142 fresh66 parallel panel: PASS\n'
