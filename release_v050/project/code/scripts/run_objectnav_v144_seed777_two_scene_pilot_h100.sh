#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
manifest="${OBJECTNAV_V144_MANIFEST:-$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json}"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
bank="$capture/wrong_scene_bank_safe.jsonl"
dev="${OBJECTNAV_V144_DEV_ROOT:-$runtime/objectnav_hm3d_v2/v144_seed777_two_scene_pilot_20260818}"
indices="0,1"
gpus=(2 3 6 7)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)
control_csv="zero_point_evidence,candidate_binding_shuffle,ptv3_backbone_zero,semantic_zero,coordinate_shuffle,semantic_shuffle,raw_rgbd_ptv3,wrong_scene_1,wrong_scene_2,wrong_scene_3"

for file in "$selection" "$partition" "$manifest" "$bank"; do test -s "$file"; done
jq -e '.status == "pass"' "$partition" >/dev/null
jq -e '
  .ground_only_fusion == true and
  .formal_navigation_evaluation_eligible == true and
  .full_predeclared_causal_claim_eligible == false and
  .ranker_source_acceptance.coordinate_specificity_user_approved_override == true and
  (.shared_task_adapter_sha256 | length) == 64
' "$manifest" >/dev/null
mkdir -p "$dev/logs"

adapter="$(jq -er '.adapter' "$manifest")"
adapter_sha="$(jq -er '.adapter_sha256' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
task_sha="$(jq -er '.shared_task_adapter_sha256' "$manifest")"
test -s "$adapter"
test -s "$task_adapter"
[[ "$(sha256sum "$adapter" | awk '{print $1}')" == "$adapter_sha" ]]
[[ "$(sha256sum "$task_adapter" | awk '{print $1}')" == "$task_sha" ]]

run_eval() {
  local policy="$1" gpu="$2" output="$3" control="$4"
  local wrong_bank=""
  if [[ "$control" == wrong_scene_* ]]; then wrong_bank="$bank"; fi
  mkdir -p "$output"
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$output" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$wrong_bank" \
  OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout
}

mapfile -t baseline_records < <(find "$dev/baseline" -type f -name 'records_*.jsonl' | sort)
reuse_baseline=0
if [[ ${#baseline_records[@]} -eq 1 \
  && -s "${baseline_records[0]}" \
  && -s "$dev/baseline_chain_audit.json" \
  && -s "$dev/baseline_videos_audit.json" \
  && -s "$dev/baseline_runtime_sanity_v65.json" ]]; then
  if jq -e '.status == "passed"' "$dev/baseline_chain_audit.json" >/dev/null \
    && jq -e '.status == "passed"' "$dev/baseline_videos_audit.json" >/dev/null \
    && jq -e '.status == "pass"' "$dev/baseline_runtime_sanity_v65.json" >/dev/null \
    && "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      --record "${baseline_records[0]}" \
      --output "$dev/baseline_videos_audit.json" >/dev/null; then
    reuse_baseline=1
  fi
fi
if [[ "$reuse_baseline" == "1" ]]; then
  printf 'v144 reusing hash-audited completed baseline\n'
else
  # The point-free shared baseline is checked first on exactly the same two
  # episodes, scan phase, GGF controller, sensors and video path.
  run_eval mtu3d_baseline "${gpus[0]}" "$dev/baseline" none \
    >"$dev/logs/baseline.log" 2>&1
  mapfile -t baseline_records < <(find "$dev/baseline" -type f -name 'records_*.jsonl' | sort)
  [[ ${#baseline_records[@]} -eq 1 && -s "${baseline_records[0]}" ]]
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
    --selection "$selection" --record "${baseline_records[0]}" --indices "$indices" \
    --expected-policy mtu3d_baseline --expected-control-mode none \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --output "$dev/baseline_chain_audit.json"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${baseline_records[0]}" --output "$dev/baseline_videos_audit.json"
  "$python" "$code/scripts/audit_objectnav_baseline_runtime_sanity_v65.py" \
    --record "${baseline_records[0]}" --expected-episode-count 2 \
    --output "$dev/baseline_runtime_sanity_v65.json"
fi

jobs=("correct|$dev/correct_seed777|none")
for control in "${controls[@]}"; do
  jobs+=("control|$dev/controls/${control}_seed777|$control")
done
for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=() names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    IFS='|' read -r kind output control <<<"${jobs[$((offset+slot))]}"
    name="${kind}_${control}_seed777"
    mapfile -t existing_records < <(find "$output" -type f -name 'records_*.jsonl' | sort)
    reuse_rollout=0
    if [[ ${#existing_records[@]} -eq 1 \
      && "$(wc -l <"${existing_records[0]}")" -eq 2 ]]; then
      if "$python" "$code/scripts/audit_navigation_videos_v30.py" \
        --record "${existing_records[0]}" \
        --output "$output/reuse_videos_audit.json" >/dev/null 2>&1; then
        reuse_rollout=1
      fi
    fi
    if [[ "$reuse_rollout" == "1" ]]; then
      printf 'v144 reusing completed rollout: %s\n' "$name"
      continue
    fi
    run_eval nav3r_zplusm_mtu3d "${gpus[$slot]}" "$output" "$control" \
      >"$dev/logs/${name}.log" 2>&1 &
    pids+=("$!") names+=("$name")
  done
  failed=0
  for slot in "${!pids[@]}"; do
    if ! wait "${pids[$slot]}"; then
      printf 'v144 rollout failed: %s\n' "${names[$slot]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

audit_rollout() {
  local directory="$1" control="$2" report="$3"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 1 && -s "${records[0]}" ]]
  args=(
    --selection "$selection" --record "${records[0]}" --indices "$indices"
    --expected-policy nav3r_zplusm_mtu3d --expected-control-mode "$control"
    --expected-adapter-kind candidate_local_v108
    --expected-adapter-sha256 "$adapter_sha"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$report"
  )
  if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" --output "${report%.json}_videos.json"
}

audit_rollout "$dev/correct_seed777" none \
  "$dev/correct_seed777_chain_audit.json"
causal_args=(--correct "777=$dev/correct_seed777")
point_args=(--correct "777=$dev/correct_seed777")
for control in "${controls[@]}"; do
  directory="$dev/controls/${control}_seed777"
  audit_rollout "$directory" "$control" \
    "$dev/controls/${control}_seed777_chain_audit.json"
  causal_args+=(--control "$control:777=$directory")
  point_args+=(--control "$control:777=$directory")
done

"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  "${causal_args[@]}" --indices "$indices" \
  --expected-seed-count 1 \
  --expected-adapter-kind candidate_local_v108 \
  --required-control-modes "$control_csv" \
  --output "$dev/v144_two_scene_causality_audit.json"
"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline" \
  "${point_args[@]}" --expected-seed-count 1 \
  --indices "$indices" --bootstrap-samples 10000 \
  --output "$dev/v144_two_scene_control_descriptive.json"

printf 'ObjectNav v144 seed777 two-scene pilot: PASS\n'
