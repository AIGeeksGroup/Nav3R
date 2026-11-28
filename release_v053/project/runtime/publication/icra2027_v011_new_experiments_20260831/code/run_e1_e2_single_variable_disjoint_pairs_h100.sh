#!/usr/bin/env bash
set -euo pipefail

experiment="${1:?usage: run_e1_e2_single_variable_disjoint_pairs_h100.sh e1_no_v183|e2_every_observation pair_smoke|formal [run_tag] [rerun_amendment]}"
scope="${2:?usage: run_e1_e2_single_variable_disjoint_pairs_h100.sh e1_no_v183|e2_every_observation pair_smoke|formal [run_tag] [rerun_amendment]}"
run_tag="${3:-r1}"
rerun_amendment="${4:-}"
[[ "$experiment" == e1_no_v183 || "$experiment" == e2_every_observation ]]
[[ "$scope" == pair_smoke || "$scope" == formal ]]
[[ "$run_tag" =~ ^[a-zA-Z0-9_]+$ ]]

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
bundle="$runtime/publication/icra2027_v011_new_experiments_20260831"
code="$runtime/staging/v187_recovery_split_gpu_r1_20260831/code"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
analysis_python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
selection="$bundle/configs/v187_identity_fresh66_selection.json"
prereg="$bundle/configs/preregistration_${experiment}_20260831.json"
amendment="$bundle/configs/preregistration_e1_e2_recovered_runtime_amendment_20260831.json"
formal_amendment="$bundle/configs/preregistration_e1_e2_formal_device_scheduling_amendment_20260831.json"
unique_render_amendment="$bundle/configs/preregistration_e1_e2_unique_render_scheduling_amendment_20260831.json"
disjoint_pair_amendment="$bundle/configs/preregistration_e1_e2_disjoint_pair_scheduling_amendment_20260831.json"
analyzer="$bundle/code/audit_analyze_e1_e2.py"
e0="$bundle/code/analyze_stop_latency_e0.py"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
mechanism="$runtime/staging/v183_active_class_safe_20260823/evidence/v182_heldout_active_class_risk_analysis.json"
control="$runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823/correct"
out="$bundle/results/${experiment}_${scope}_disjoint_pairs_${run_tag}"

test ! -e "$out"
for file in "$selection" "$prereg" "$amendment" "$formal_amendment" "$unique_render_amendment" "$disjoint_pair_amendment" "$analyzer" "$e0" "$aggregate" "$task" "$adapter" "$report" "$control"; do test -e "$file"; done
if [[ -n "$rerun_amendment" ]]; then test -f "$rerun_amendment"; fi
test "$(sha256sum "$selection" | awk '{print $1}')" = 54e2a4cb43ecb2698bc10dbe35075b9a2a57ebf6f258a2428aa7b7e7997db20b
test "$(sha256sum "$adapter" | awk '{print $1}')" = 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
test "$(sha256sum "$task" | awk '{print $1}')" = ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45
test "$(sha256sum "$code/scripts/run_objectnav_v26_eval_h100.sh" | awk '{print $1}')" = 4b64c090d47c6e8db6c208a8629adbab2061b9c84ecf0272c12827c61a460b48
test "$(sha256sum "$code/scripts/run_mtu3d_objectnav_ab.py" | awk '{print $1}')" = 17ad9d19946f46b5af8983541d3e1500082a7356b8c6dd7180b95e7bc1e7e288
test "$(sha256sum "$code/scripts/mtu3d_objectnav_worker.py" | awk '{print $1}')" = 9a5ee91d3c55d8cab17d83b12d9d69a4e83a40ca004cee4d02573d9bfd8e4e79
test "$(sha256sum "$code/nav3r/navigation/objectnav_online.py" | awk '{print $1}')" = 053d9579ccb7fd349427bf2d0e932f2730eac014db59f8a8266fe3edfc924b94
test "$(sha256sum "$code/nav3r/navigation/mtu3d_objectnav.py" | awk '{print $1}')" = ec19ad1e1c77927118293f668d690342860695577a69d69f88b32a775b463454
test "$(sha256sum "$code/nav3r/integration/mtu3d_ptv3_active_class_safe_v183.py" | awk '{print $1}')" = e0255f40d9a328f069212f160e74b59fcf7d08411f05a05e0da0e71b72b8f011
test "$(sha256sum "$code/nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py" | awk '{print $1}')" = 19b5a9231b7f956a51842246756d951f9d8a23eb2826f9ebbf86897dbbaf55af
jq -e '.episode_count == 66 and .selection_sha256 == "e05e36befc492b6cd872fc933b2ef2acdd448062aee9c3231038a7abc0ac5ccf"' "$selection" >/dev/null
jq -e --arg experiment "$experiment" '.experiment == $experiment and .created_before_outcomes == true' "$prereg" >/dev/null
jq -e '.created_before_recovered_smoke_outcomes == true and .runtime_fix.model_or_method_changed == false' "$amendment" >/dev/null
jq -e '.created_before_recovered_smoke_outcomes == true and .scheduling_changes_experimental_protocol == false' "$formal_amendment" >/dev/null
jq -e '.created_before_unique_render_smoke_outcomes == true and .model_or_method_changed == false' "$unique_render_amendment" >/dev/null
jq -e '.created_before_any_e1_or_e2_formal_outcomes == true and .replacement_schedule.physical_gpu_disjoint_across_concurrent_jobs == true and .experimental_protocol_changed == false' "$disjoint_pair_amendment" >/dev/null
jq -e '.passed == true and .predeclared_online_seed_selection.selected_seed == 123' "$aggregate" >/dev/null
"$analysis_python" -m py_compile "$analyzer" "$e0"

active=1
mechanism_arg="$mechanism"
schedule=defer_commit_until_translation
if [[ "$experiment" == e1_no_v183 ]]; then
  active=0
  mechanism_arg=""
else
  schedule=every_observation
fi

mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
cp "$prereg" "$out/preregistration.json"
cp "$amendment" "$out/preregistration_runtime_amendment.json"
cp "$formal_amendment" "$out/preregistration_formal_device_scheduling_amendment.json"
cp "$unique_render_amendment" "$out/preregistration_unique_render_scheduling_amendment.json"
cp "$disjoint_pair_amendment" "$out/preregistration_disjoint_pair_scheduling_amendment.json"
input_files=("$selection" "$prereg" "$amendment" "$formal_amendment" "$unique_render_amendment" "$disjoint_pair_amendment" "$analyzer" "$e0" "$0")
if [[ -n "$rerun_amendment" ]]; then
  cp "$rerun_amendment" "$out/preregistration_clean_rerun_amendment.json"
  input_files+=("$rerun_amendment")
fi
sha256sum "${input_files[@]}" > "$out/input_sha256s.txt"
date -Is > "$out/launched_at.txt"

run_job() {
  local worker_gpu="$1" render_gpu="$2" indices="$3"
  test "$worker_gpu" != "$render_gpu"
  local target="$out/treatment/worker${worker_gpu}_render${render_gpu}_$(echo "$indices" | tr ',' '_')"
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=1 \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE="$schedule" \
  OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="${worker_gpu},${render_gpu}" \
  OBJECTNAV_V26_HABITAT_GPU_INDEX=1 \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$worker_gpu" "$indices" rollout \
      >"$out/logs/treatment_worker${worker_gpu}_render${render_gpu}_$(echo "$indices" | tr ',' '_').log" 2>&1
}

run_wave() {
  local first_indices="$1" second_indices="$2"
  run_job 5 4 "$first_indices" & first_pid=$!
  run_job 7 6 "$second_indices" & second_pid=$!
  local failed=0
  if ! wait "$first_pid"; then failed=1; fi
  if ! wait "$second_pid"; then failed=1; fi
  test "$failed" -eq 0
}

if [[ "$scope" == pair_smoke ]]; then
  indices=0,1
  run_wave 0 1
  expected_records=2
else
  indices=0-65
  run_wave "0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16" "17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33"
  run_wave "34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49" "50,51,52,53,54,55,56,57,58,59,60,61,62,63,64,65"
  expected_records=4
fi

mapfile -t records < <(find "$out/treatment" -type f -name 'records_*.jsonl' | sort)
test "${#records[@]}" -eq "$expected_records"
audit_args=(--selection "$selection" --indices "$indices" --expected-control-mode none \
  --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --minimum-zplusm-acceptance 0.0 --expected-policy nav3r_zplusm_mtu3d \
  --expected-adapter-kind candidate_local_v182 --expected-adapter-sha256 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b \
  --require-zplusm --output "$out/treatment_chain_audit.json")
video_args=()
for record in "${records[@]}"; do audit_args+=(--record "$record"); video_args+=(--record "$record"); done
"$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
"$python" "$code/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" --output "$out/treatment_video_audit.json"
"$python" "$code/scripts/summarize_zplusm_runtime_v26.py" --record "$out/treatment" --output "$out/treatment_zplusm_summary.json" > "$out/treatment_zplusm_summary.stdout.json"
"$analysis_python" "$analyzer" --experiment "$experiment" --treatment-root "$out/treatment" \
  --control-root "$control" --selection "$selection" --indices "$indices" \
  --output-json "$out/analysis.json" --output-csv "$out/summary.csv" --bootstrap-samples 100000 \
  > "$out/analysis.stdout.json"
jq -e '.status == "passed"' "$out/analysis.json" >/dev/null
date -Is > "$out/completed_at.txt"
printf '%s %s: COMPLETE\n' "$experiment" "$scope"
