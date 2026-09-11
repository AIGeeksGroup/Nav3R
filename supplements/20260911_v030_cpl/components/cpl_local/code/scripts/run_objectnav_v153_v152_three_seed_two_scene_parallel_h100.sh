#!/usr/bin/env bash
set -euo pipefail

# Two-scene anomaly/chain gate only.  It is launched only after all three
# independently trained v152 adapters pass the full HM3D-train held-out causal
# gate.  Eight GPUs run the preregistered online conditions in parallel; no
# navigation outcome is used to select a seed, checkpoint, threshold, or
# wrong-scene source.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
export PYTHONPATH="$code"

selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
partition="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/partition_audit.json"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
bank="$capture/wrong_scene_bank_safe.jsonl"
task_root="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
task_adapter="$task_root/best_objectnav_task_adapter.pt"
dev="${OBJECTNAV_V153_DEV_ROOT:-$runtime/objectnav_hm3d_v2/v153_v152_three_seed_two_scene_20260818}"
indices="0,1"
seeds=(42 123 777)
gpus=(0 1 2 3 4 5 6 7)
controls=(
  zero_point_evidence candidate_binding_shuffle ptv3_backbone_zero
  semantic_zero coordinate_shuffle semantic_shuffle raw_rgbd_ptv3
  wrong_scene_1 wrong_scene_2 wrong_scene_3
)
control_csv="zero_point_evidence,candidate_binding_shuffle,ptv3_backbone_zero,semantic_zero,coordinate_shuffle,semantic_shuffle,raw_rgbd_ptv3,wrong_scene_1,wrong_scene_2,wrong_scene_3"

for file in "$selection" "$partition" "$bank" "$task_adapter"; do test -s "$file"; done
jq -e '.status == "pass"' "$partition" >/dev/null
[[ "$(jq -er '.episodes | length' "$selection")" -eq 12 ]]
[[ "$(jq -er '[.episodes[].scene_id] | unique | length' "$selection")" -eq 12 ]]
mkdir -p "$dev/logs"

declare -A adapters reports adapter_shas
for seed in "${seeds[@]}"; do
  train="$runtime/ptv3/objectnav_v152_advantage_query_seed${seed}_20260818"
  adapters[$seed]="$train/best_adapter_v152.pt"
  reports[$seed]="$train/training_report.json"
  test -s "${adapters[$seed]}"
  test -s "${reports[$seed]}"
  jq -e '
    .schema == "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152"
    and .status == "pass"
    and .fusion_mode == "objectnav_v152"
    and .official_hm3d_train_only == true
    and .formal_hm3d_validation_touched == false
    and .controls_used_for_checkpoint_selection == false
    and .controls_evaluated_only_after_checkpoint_freeze == true
    and .overall_gates.causal_bridge_gate_passed == true
    and .final_causal_evaluation.strict_bridge_gate.passed == true
  ' "${reports[$seed]}" >/dev/null
  adapter_shas[$seed]="$(sha256sum "${adapters[$seed]}" | awk '{print $1}')"
  [[ "${adapter_shas[$seed]}" == "$(jq -er '.adapter_checkpoint_sha256' "${reports[$seed]}")" ]]
done

"$python" - "$dev/preregistration.json" <<'PY'
import json, pathlib, sys
path = pathlib.Path(sys.argv[1])
payload = {
    "schema": "nav3r-objectnav-v152-three-seed-two-scene-preregistration/v1",
    "role": "two_scene_chain_and_anomaly_gate_not_efficacy_estimate",
    "indices": [0, 1],
    "seeds": [42, 123, 777],
    "controls": [
        "zero_point_evidence", "candidate_binding_shuffle", "ptv3_backbone_zero",
        "semantic_zero", "coordinate_shuffle", "semantic_shuffle",
        "raw_rgbd_ptv3", "wrong_scene_1", "wrong_scene_2", "wrong_scene_3",
    ],
    "parallel_gpu_count": 8,
    "navigation_outcomes_used_for_selection": False,
    "videos_required": True,
}
path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
PY

run_eval() {
  local policy="$1" gpu="$2" output="$3" control="$4" seed="$5"
  local adapter="${adapters[$seed]}" report="${reports[$seed]}" wrong_bank=""
  if [[ "$control" == wrong_scene_* ]]; then wrong_bank="$bank"; fi
  mkdir -p "$output"
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_ROOT="$output" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_WRONG_SCENE_BANK="$wrong_bank" \
  OBJECTNAV_V26_TASK_ADAPTER="$task_adapter" \
  OBJECTNAV_V26_ADAPTER_REPORT="${report}" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout
}

run_or_reuse() {
  local policy="$1" gpu="$2" output="$3" control="$4" seed="$5" name="$6"
  mapfile -t records < <(find "$output" -type f -name 'records_*.jsonl' 2>/dev/null | sort)
  if [[ ${#records[@]} -eq 1 && "$(wc -l <"${records[0]}")" -eq 2 ]] \
    && "$python" "$code/scripts/audit_navigation_videos_v30.py" \
      --record "${records[0]}" --output "$output/reuse_videos_audit.json" \
      >/dev/null 2>&1; then
    printf 'v153 reusing completed rollout: %s\n' "$name"
    return 0
  fi
  run_eval "$policy" "$gpu" "$output" "$control" "$seed" \
    >"$dev/logs/${name}.log" 2>&1
}

# Reconfirm the point-free baseline first on exactly the same episodes,
# sensors, scan phase, GGF controller and video path.
run_or_reuse mtu3d_baseline "${gpus[0]}" "$dev/baseline" none 777 baseline
mapfile -t baseline_records < <(find "$dev/baseline" -type f -name 'records_*.jsonl' | sort)
[[ ${#baseline_records[@]} -eq 1 && "$(wc -l <"${baseline_records[0]}")" -eq 2 ]]
"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" \
  --selection "$selection" --record "${baseline_records[0]}" --indices "$indices" \
  --expected-policy mtu3d_baseline --expected-control-mode none \
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --output "$dev/baseline_chain_audit.json"
"$python" "$code/scripts/audit_navigation_videos_v30.py" \
  --record "${baseline_records[0]}" --output "$dev/baseline_videos_audit.json"
"$python" "$code/scripts/audit_objectnav_baseline_runtime_sanity_v65.py" \
  --record "${baseline_records[0]}" --expected-episode-count 2 \
  --output "$dev/baseline_runtime_sanity.json"

jobs=()
for seed in "${seeds[@]}"; do
  jobs+=("$seed|none|$dev/correct_seed${seed}|correct_seed${seed}")
  for control in "${controls[@]}"; do
    jobs+=("$seed|$control|$dev/controls/${control}_seed${seed}|${control}_seed${seed}")
  done
done

for ((offset=0; offset<${#jobs[@]}; offset+=${#gpus[@]})); do
  pids=() names=()
  for ((slot=0; slot<${#gpus[@]} && offset+slot<${#jobs[@]}; slot++)); do
    IFS='|' read -r seed control output name <<<"${jobs[$((offset+slot))]}"
    run_or_reuse nav3r_zplusm_mtu3d "${gpus[$slot]}" \
      "$output" "$control" "$seed" "$name" &
    pids+=("$!") names+=("$name")
  done
  failed=0
  for slot in "${!pids[@]}"; do
    if ! wait "${pids[$slot]}"; then
      printf 'v153 rollout failed: %s\n' "${names[$slot]}" >&2
      failed=1
    fi
  done
  [[ "$failed" -eq 0 ]]
done

audit_rollout() {
  local directory="$1" control="$2" seed="$3" report="$4"
  mapfile -t records < <(find "$directory" -type f -name 'records_*.jsonl' | sort)
  [[ ${#records[@]} -eq 1 && "$(wc -l <"${records[0]}")" -eq 2 ]]
  args=(
    --selection "$selection" --record "${records[0]}" --indices "$indices"
    --expected-policy nav3r_zplusm_mtu3d --expected-control-mode "$control"
    --expected-adapter-kind candidate_local_v152
    --expected-adapter-sha256 "${adapter_shas[$seed]}"
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection
    --output "$report"
  )
  if [[ "$control" != raw_rgbd_ptv3 ]]; then args+=(--require-zplusm); fi
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" \
    --record "${records[0]}" --output "${report%.json}_videos.json"
}

causal_args=()
point_args=()
for seed in "${seeds[@]}"; do
  audit_rollout "$dev/correct_seed${seed}" none "$seed" \
    "$dev/correct_seed${seed}_chain_audit.json"
  causal_args+=(--correct "$seed=$dev/correct_seed${seed}")
  point_args+=(--correct "$seed=$dev/correct_seed${seed}")
  for control in "${controls[@]}"; do
    directory="$dev/controls/${control}_seed${seed}"
    audit_rollout "$directory" "$control" "$seed" \
      "$dev/controls/${control}_seed${seed}_chain_audit.json"
    causal_args+=(--control "$control:$seed=$directory")
    point_args+=(--control "$control:$seed=$directory")
  done
done

"$python" "$code/scripts/audit_objectnav_v44_pilot_causality.py" \
  --selection "$selection" --baseline "$dev/baseline" \
  "${causal_args[@]}" --indices "$indices" --expected-seed-count 3 \
  --expected-adapter-kind candidate_local_v152 \
  --required-control-modes "$control_csv" \
  --output "$dev/v153_two_scene_causality_audit.json"
"$python" "$code/scripts/analyze_online_point_controls_v30.py" \
  --task objectnav --selection "$selection" --baseline "$dev/baseline" \
  "${point_args[@]}" --expected-seed-count 3 --indices "$indices" \
  --bootstrap-samples 10000 \
  --output "$dev/v153_two_scene_control_descriptive.json"
jq -e '.status == "pass"' "$dev/v153_two_scene_causality_audit.json" >/dev/null
printf 'ObjectNav v153 v152 three-seed two-scene parallel pilot: PASS\n'
