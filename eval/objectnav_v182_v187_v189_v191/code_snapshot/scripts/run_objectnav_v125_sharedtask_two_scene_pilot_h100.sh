#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
manifest="${OBJECTNAV_V125_MANIFEST:-$runtime/ptv3/objectnav_v124_sharedtask_deploy_three_seed_20260818/deploy_manifest.json}"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
bank="$capture/teacher_labels_complete600.jsonl"
dev="${OBJECTNAV_V125_DEV_ROOT:-$runtime/objectnav_hm3d_v2/v125_sharedtask_two_scene_pilot_20260818}"
indices="0,1"
seeds=(42 123 777)
gpus=(0 1 2 3 4 5 6 7)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)
control_csv="zero_point_evidence,candidate_binding_shuffle,ptv3_backbone_zero,semantic_zero,coordinate_shuffle,semantic_shuffle,raw_rgbd_ptv3,wrong_scene_1,wrong_scene_2,wrong_scene_3"

for file in "$selection" "$partition" "$manifest" "$bank"; do test -s "$file"; done
jq -e '.status == "pass"' "$partition" >/dev/null
jq -e '.status == "pass" and .ground_only_fusion == true and (.shared_point_free_task_adapter_sha256 | length) == 64' \
  "$manifest" >/dev/null
mkdir -p "$dev/logs"

adapter_for_seed() { jq -er --arg seed "$1" '.models[$seed].adapter' "$manifest"; }
adapter_sha_for_seed() { jq -er --arg seed "$1" '.models[$seed].adapter_sha256' "$manifest"; }
task_adapter="$(jq -er '.shared_point_free_task_adapter' "$manifest")"
task_sha="$(jq -er '.shared_point_free_task_adapter_sha256' "$manifest")"
test -s "$task_adapter"
[[ "$(sha256sum "$task_adapter" | awk '{print $1}')" == "$task_sha" ]]

run_eval() {
  local policy="$1" adapter="$2" gpu="$3" output="$4" control="$5"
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

baseline_adapter="$(adapter_for_seed 42)"
run_eval mtu3d_baseline "$baseline_adapter" "${gpus[0]}" \
  "$dev/baseline" none >"$dev/logs/baseline.log" 2>&1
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

jobs=()
for seed in "${seeds[@]}"; do
  jobs+=("correct|$seed|$dev/correct_seed${seed}|none")
  for control in "${controls[@]}"; do
    jobs+=("control|$seed|$dev/controls/${control}_seed${seed}|$control")
  done
done

for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=() names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    IFS='|' read -r kind seed output control <<<"${jobs[$((offset+slot))]}"
    name="${kind}_${control}_seed${seed}"
    run_eval nav3r_zplusm_mtu3d "$(adapter_for_seed "$seed")" \
      "${gpus[$slot]}" "$output" "$control" >"$dev/logs/${name}.log" 2>&1 &
    pids+=("$!") names+=("$name")
  done
  failed=0
  for slot in "${!pids[@]}"; do
    if ! wait "${pids[$slot]}"; then
      printf 'v125 rollout failed: %s\n' "${names[$slot]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

audit_rollout() {
  local directory="$1" control="$2" seed="$3" report="$4"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 1 && -s "${records[0]}" ]]
  args=(
    --selection "$selection" --record "${records[0]}" --indices "$indices"
    --expected-policy nav3r_zplusm_mtu3d --expected-control-mode "$control"
    --expected-adapter-kind candidate_local_v108
    --expected-adapter-sha256 "$(adapter_sha_for_seed "$seed")"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$report"
  )
  if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" --output "${report%.json}_videos.json"
}

causal_args=() point_analysis_args=()
for seed in "${seeds[@]}"; do
  audit_rollout "$dev/correct_seed${seed}" none "$seed" \
    "$dev/correct_seed${seed}_chain_audit.json"
  causal_args+=(--correct "$seed=$dev/correct_seed${seed}")
  point_analysis_args+=(--correct "$seed=$dev/correct_seed${seed}")
  for control in "${controls[@]}"; do
    directory="$dev/controls/${control}_seed${seed}"
    audit_rollout "$directory" "$control" "$seed" \
      "$dev/controls/${control}_seed${seed}_chain_audit.json"
    causal_args+=(--control "$control:$seed=$directory")
    point_analysis_args+=(--control "$control:$seed=$directory")
  done
done

"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  "${causal_args[@]}" --indices "$indices" \
  --expected-adapter-kind candidate_local_v108 \
  --required-control-modes "$control_csv" \
  --output "$dev/v125_two_scene_causality_audit.json"
"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  --seed "42=$dev/correct_seed42" --seed "123=$dev/correct_seed123" \
  --seed "777=$dev/correct_seed777" --indices "$indices" \
  --bootstrap-samples 10000 \
  --output "$dev/v125_two_scene_navigation_descriptive.json"
"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline" \
  "${point_analysis_args[@]}" --indices "$indices" --bootstrap-samples 10000 \
  --output "$dev/v125_two_scene_control_descriptive.json"

printf 'ObjectNav v125 shared-task two-scene pilot: PASS\n'
