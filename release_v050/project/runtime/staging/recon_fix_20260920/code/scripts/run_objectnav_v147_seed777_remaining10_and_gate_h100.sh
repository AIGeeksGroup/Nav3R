#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
manifest="$runtime/ptv3/objectnav_v143_seed777_userapproved_deploy_20260818/deploy_manifest.json"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
bank="$capture/wrong_scene_bank_safe.jsonl"
dev="${OBJECTNAV_V147_DEV_ROOT:-$runtime/objectnav_hm3d_v2/v144_seed777_two_scene_pilot_20260818}"
indices="2-11"
all_indices="0-11"
gpus=(2 3 6 7)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)

for file in "$selection" "$partition" "$manifest" "$bank" \
  "$dev/v144_two_scene_causality_audit.json"; do test -s "$file"; done
jq -e '.status == "pass"' "$dev/v144_two_scene_causality_audit.json" >/dev/null
jq -e '.status == "pass"' "$partition" >/dev/null
adapter="$(jq -er '.adapter' "$manifest")"
adapter_sha="$(jq -er '.adapter_sha256' "$manifest")"
task_adapter="$(jq -er '.shared_task_adapter' "$manifest")"
test -s "$adapter"; test -s "$task_adapter"
mkdir -p "$dev/logs/remaining10"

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
      "$policy" "$adapter" "$gpu" "$indices" remaining10
}

jobs=("baseline|$dev/baseline/remaining10|none")
jobs+=("correct|$dev/correct_seed777/remaining10|none")
for control in "${controls[@]}"; do
  jobs+=("control_${control}|$dev/controls/${control}_seed777/remaining10|$control")
done
for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=() names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    IFS='|' read -r name output control <<<"${jobs[$((offset+slot))]}"
    policy=nav3r_zplusm_mtu3d
    if [[ "$name" == baseline ]]; then policy=mtu3d_baseline; fi
    mapfile -t existing_records < <(find "$output" -type f -name 'records_*.jsonl' | sort)
    reuse_rollout=0
    if [[ ${#existing_records[@]} -eq 1 \
      && "$(wc -l <"${existing_records[0]}")" -eq 10 ]]; then
      if "$python" "$code/scripts/audit_navigation_videos_v30.py" \
        --record "${existing_records[0]}" \
        --output "$output/reuse_videos_audit.json" >/dev/null 2>&1; then
        reuse_rollout=1
      fi
    fi
    if [[ "$reuse_rollout" == "1" ]]; then
      printf 'v147 reusing completed remaining-10 rollout: %s\n' "$name"
      continue
    fi
    run_eval "$policy" "${gpus[$slot]}" "$output" "$control" \
      >"$dev/logs/remaining10/${name}.log" 2>&1 &
    pids+=("$!") names+=("$name")
  done
  failed=0
  for slot in "${!pids[@]}"; do
    if ! wait "${pids[$slot]}"; then
      printf 'v147 rollout failed: %s\n' "${names[$slot]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

audit_combined() {
  local directory="$1" policy="$2" control="$3" report="$4"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 2 ]]
  args=(
    --selection "$selection" --indices "$all_indices"
    --expected-policy "$policy" --expected-control-mode "$control"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$report"
  )
  video_args=()
  for record in "${records[@]}"; do
    test -s "$record"; args+=(--record "$record"); video_args+=(--record "$record")
  done
  if [[ "$policy" == nav3r_zplusm_mtu3d ]]; then
    args+=(--expected-adapter-kind candidate_local_v108 --expected-adapter-sha256 "$adapter_sha")
    if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    "${video_args[@]}" --output "${report%.json}_videos.json"
}

audit_combined "$dev/baseline" mtu3d_baseline none "$dev/baseline/dev12_chain_audit.json"
audit_combined "$dev/correct_seed777" nav3r_zplusm_mtu3d none \
  "$dev/correct_seed777/dev12_chain_audit.json"
causal_args=(--correct "777=$dev/correct_seed777")
point_args=(--correct "777=$dev/correct_seed777")
for control in "${controls[@]}"; do
  directory="$dev/controls/${control}_seed777"
  audit_combined "$directory" nav3r_zplusm_mtu3d "$control" \
    "$directory/dev12_chain_audit.json"
  causal_args+=(--control "$control:777=$directory")
  point_args+=(--control "$control:777=$directory")
done

control_csv="zero_point_evidence,candidate_binding_shuffle,ptv3_backbone_zero,semantic_zero,coordinate_shuffle,semantic_shuffle,raw_rgbd_ptv3,wrong_scene_1,wrong_scene_2,wrong_scene_3"
"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  "${causal_args[@]}" --indices "$all_indices" --expected-episode-count 12 \
  --expected-seed-count 1 --expected-adapter-kind candidate_local_v108 \
  --required-control-modes "$control_csv" --minimum-changed-pair-rate 0.80 \
  --output "$dev/v147_dev12_online_causality_audit.json"
"$python" "$code/scripts/analyze_objectnav_v15_multiseed.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  --seed "777=$dev/correct_seed777" --expected-seed-count 1 \
  --indices "$all_indices" --bootstrap-samples 100000 \
  --output "$dev/v147_dev12_navigation_analysis.json"
"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline" \
  "${point_args[@]}" --expected-seed-count 1 --indices "$all_indices" \
  --bootstrap-samples 100000 \
  --output "$dev/v147_dev12_control_analysis.json"
"$python" "$code/scripts/gate_objectnav_v147_seed777_dev12.py" \
  --navigation-analysis "$dev/v147_dev12_navigation_analysis.json" \
  --control-analysis "$dev/v147_dev12_control_analysis.json" \
  --causality-audit "$dev/v147_dev12_online_causality_audit.json" \
  --partition-audit "$partition" --output "$dev/v147_dev12_efficacy_gate.json"

printf 'ObjectNav v147 seed777 remaining ten scenes and gate: PASS\n'
