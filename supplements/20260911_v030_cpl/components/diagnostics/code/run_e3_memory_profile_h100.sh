#!/usr/bin/env bash
set -euo pipefail

scope="${1:?usage: run_e3_memory_profile_h100.sh smoke|formal}"
[[ "$scope" == smoke || "$scope" == formal ]]

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
bundle="$runtime/publication/icra2027_v011_new_experiments_20260831"
code="$runtime/staging/v187_e3_memory_profile_20260831/code"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
analysis_python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
selection="$bundle/configs/e3_memory_profile_selection12_20260831.json"
prereg="$bundle/configs/preregistration_e3_memory_profile_20260831.json"
scheduling_amendment="$bundle/configs/preregistration_e3_disjoint_pair_scheduling_amendment_20260831.json"
scope_amendment="$bundle/configs/preregistration_e3_smoke_analysis_scope_amendment_20260831.json"
analyzer="$bundle/code/analyze_e3_memory_profile.py"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
mechanism="$runtime/staging/v183_active_class_safe_20260823/evidence/v182_heldout_active_class_risk_analysis.json"
archived="$runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823"
out="$bundle/results/e3_memory_profile_${scope}_disjoint_pairs_r1"

test ! -e "$out"
for file in "$selection" "$prereg" "$scheduling_amendment" "$scope_amendment" "$analyzer" "$aggregate" "$task" "$adapter" "$report" "$mechanism" "$archived/baseline" "$archived/correct"; do test -e "$file"; done
test "$(sha256sum "$selection" | awk '{print $1}')" = 493340c7c3ce770e3e03f1b114e45df4eacc7449d3a8447407f2b8e0bbd74d11
test "$(sha256sum "$code/scripts/run_objectnav_v26_eval_h100.sh" | awk '{print $1}')" = 4b64c090d47c6e8db6c208a8629adbab2061b9c84ecf0272c12827c61a460b48
test "$(sha256sum "$code/scripts/run_mtu3d_objectnav_ab.py" | awk '{print $1}')" = 17ad9d19946f46b5af8983541d3e1500082a7356b8c6dd7180b95e7bc1e7e288
test "$(sha256sum "$code/scripts/mtu3d_objectnav_worker.py" | awk '{print $1}')" = cc8594dbc11b87da030090dceb96fadd0794b9ed4e84436624e164a9bfbe43d7
test "$(sha256sum "$adapter" | awk '{print $1}')" = 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
test "$(sha256sum "$task" | awk '{print $1}')" = ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45
jq -e '.created_before_profile_outcomes == true and .episode_count == 12 and .selection_sha256 == "31e49bec0d16749cf31963b9ddc6bca340268baa800c204f2e27fcfda41c05d9"' "$selection" >/dev/null
jq -e '.created_before_profile_outcomes == true and .selection.paired_trajectory_count == 24' "$prereg" >/dev/null
jq -e '.created_before_e3_profile_outcomes == true and .model_data_metrics_or_thresholds_changed == false and .smoke_subset.indices == [0] and .formal_subset.indices == [0,1,2,3,4,5,6,7,8,9,10,11]' "$scope_amendment" >/dev/null
"$analysis_python" -m py_compile "$analyzer" "$code/scripts/mtu3d_objectnav_worker.py"

mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
cp "$prereg" "$out/preregistration.json"
cp "$scheduling_amendment" "$out/scheduling_amendment.json"
cp "$scope_amendment" "$out/smoke_analysis_scope_amendment.json"
sha256sum "$selection" "$prereg" "$scheduling_amendment" "$scope_amendment" "$analyzer" "$code/scripts/mtu3d_objectnav_worker.py" "$0" > "$out/input_sha256s.txt"
date -Is > "$out/launched_at.txt"

run_one() {
  local arm="$1" index="$2" worker_gpu="$3" render_gpu="$4"
  test "$worker_gpu" != "$render_gpu"
  local policy=mtu3d_baseline active=0 mechanism_arg="" report_arg="" aggregate_arg="" counterfactual=0
  if [[ "$arm" == correct ]]; then
    policy=nav3r_zplusm_mtu3d
    active=1
    mechanism_arg="$mechanism"
    report_arg="$report"
    aggregate_arg="$aggregate"
    counterfactual=1
  fi
  local target="$out/$arm/index${index}_worker${worker_gpu}_render${render_gpu}"
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$counterfactual" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation \
  OBJECTNAV_V26_CUDA_VISIBLE_DEVICES="${worker_gpu},${render_gpu}" \
  OBJECTNAV_V26_HABITAT_GPU_INDEX=1 \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$worker_gpu" "$index" rollout \
      >"$out/logs/${arm}_index${index}_worker${worker_gpu}_render${render_gpu}.log" 2>&1
}

run_disjoint_pair() {
  local index="$1" baseline_worker baseline_render correct_worker correct_render
  if (( index % 2 == 0 )); then
    baseline_worker=5
    baseline_render=4
    correct_worker=7
    correct_render=6
  else
    baseline_worker=7
    baseline_render=6
    correct_worker=5
    correct_render=4
  fi
  run_one baseline "$index" "$baseline_worker" "$baseline_render" & baseline_pid=$!
  run_one correct "$index" "$correct_worker" "$correct_render" & correct_pid=$!
  local failed=0
  if ! wait "$baseline_pid"; then failed=1; fi
  if ! wait "$correct_pid"; then failed=1; fi
  test "$failed" -eq 0
}

if [[ "$scope" == smoke ]]; then
  run_one baseline 0 5 4 & baseline_pid=$!
  run_one correct 0 7 6 & correct_pid=$!
  failed=0
  if ! wait "$baseline_pid"; then failed=1; fi
  if ! wait "$correct_pid"; then failed=1; fi
  test "$failed" -eq 0
  indices=0
else
  for index in $(seq 0 11); do
    run_disjoint_pair "$index"
  done
  indices=0-11
fi

for arm in baseline correct; do
  mapfile -t records < <(find "$out/$arm" -type f -name 'records_*.jsonl' | sort)
  expected=12
  [[ "$scope" == smoke ]] && expected=1
  test "${#records[@]}" -eq "$expected"
  audit_args=(--selection "$selection" --indices "$indices" --expected-control-mode none \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --minimum-zplusm-acceptance 0.0 --expected-policy mtu3d_baseline \
    --output "$out/${arm}_chain_audit.json")
  if [[ "$arm" == correct ]]; then
    audit_args=(--selection "$selection" --indices "$indices" --expected-control-mode none \
      --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
      --minimum-zplusm-acceptance 0.0 --expected-policy nav3r_zplusm_mtu3d \
      --expected-adapter-kind candidate_local_v182 --expected-adapter-sha256 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b \
      --require-zplusm --output "$out/${arm}_chain_audit.json")
  fi
  video_args=()
  for record in "${records[@]}"; do audit_args+=(--record "$record"); video_args+=(--record "$record"); done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" --output "$out/${arm}_video_audit.json"
done

"$analysis_python" "$analyzer" --selection "$selection" \
  --baseline-root "$out/baseline" --correct-root "$out/correct" \
  --archived-baseline-root "$archived/baseline" --archived-correct-root "$archived/correct" \
  --instrumented-worker "$code/scripts/mtu3d_objectnav_worker.py" \
  --scope "$scope" --indices "$indices" \
  --output-json "$out/analysis.json" --output-csv "$out/episodes.csv" \
  > "$out/analysis.stdout.json"
jq -e '.status == "passed"' "$out/analysis.json" >/dev/null
date -Is > "$out/completed_at.txt"
printf 'e3 memory profile %s: COMPLETE\n' "$scope"
