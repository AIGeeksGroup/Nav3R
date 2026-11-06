#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v183_active_class_safe_20260823/code"
evidence="$root/runtime/staging/v183_active_class_safe_20260823/evidence"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$evidence/v187_identity_fresh66_selection.json"
prereg="$evidence/v187_state_synced_confirmatory66_preregistration.json"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
out="${OBJECTNAV_V187_ROOT:-$runtime/objectnav_hm3d_v2/v187_state_synced_confirmatory66_r1_20260823}"

test ! -e "$out"
for file in "$selection" "$prereg" "$mechanism" "$aggregate" "$task" "$adapter" "$report"; do test -s "$file"; done
jq -e '.schema == "nav3r-hm3d-objectnav-selection/v187-identity-fresh66" and .episode_count == 66 and .unique_scene_count == 14 and .navigation_metrics_read_or_used == false and .navigation_metric_fields_copied_to_output == false and (.category_counts | to_entries | all(.value == 11)) and .selection_sha256 == "e05e36befc492b6cd872fc933b2ef2acdd448062aee9c3231038a7abc0ac5ccf"' "$selection" >/dev/null
jq -e '.schema == "nav3r-objectnav-v187-state-synced-confirmatory66-preregistration/v1" and .conditions == ["baseline", "correct"] and .selection_internal_sha256 == "e05e36befc492b6cd872fc933b2ef2acdd448062aee9c3231038a7abc0ac5ccf"' "$prereg" >/dev/null
jq -e '.passed == true and .predeclared_online_seed_selection.selected_seed == 123' "$aggregate" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
"$python" - "$code" "$prereg" <<'PY'
import hashlib, json, pathlib, sys
code = pathlib.Path(sys.argv[1])
payload = json.loads(pathlib.Path(sys.argv[2]).read_text(encoding="utf-8"))
for name, expected in payload["code_sha256"].items():
    # The launcher verifies every other frozen source; self-verification would
    # make the preregistration hash circular.
    if name == "scripts/run_objectnav_v187_state_synced_confirmatory66_h100.sh":
        continue
    actual = hashlib.sha256((code / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"code SHA drift for {name}: {actual} != {expected}")
PY
if [[ "${OBJECTNAV_V187_PREFLIGHT_ONLY:-0}" == 1 ]]; then
  printf 'ObjectNav v187 preflight: PASS\n'
  exit 0
fi
mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
cp "$prereg" "$out/preregistration.json"

run_job() {
  local label="$1" policy="$2" gpu="$3" indices="$4" active="$5"
  local target="$out/$label/gpu${gpu}_$(echo "$indices" | tr ',' '_')" mechanism_arg="" report_arg="" aggregate_arg=""
  if [[ "$active" == 1 ]]; then mechanism_arg="$mechanism"; report_arg="$report"; aggregate_arg="$aggregate"; fi
  OBJECTNAV_V26_CODE_ROOT="$code" OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$active" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg" OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" "$policy" "$adapter" "$gpu" "$indices" rollout \
    >"$out/logs/${label}_gpu${gpu}_$(echo "$indices" | tr ',' '_').log" 2>&1
}

# Four processes per H100: two baseline shards and two point-policy shards.
shards=("0,1,2,3,4,5,6,7,8" "9,10,11,12,13,14,15,16" "17,18,19,20,21,22,23,24,25" "26,27,28,29,30,31,32,33" "34,35,36,37,38,39,40,41" "42,43,44,45,46,47,48,49" "50,51,52,53,54,55,56,57" "58,59,60,61,62,63,64,65")
gpus=(4 4 5 5 6 6 7 7)
pids=()
for slot in "${!shards[@]}"; do
  run_job baseline mtu3d_baseline "${gpus[$slot]}" "${shards[$slot]}" 0 & pids+=("$!")
  run_job correct nav3r_zplusm_mtu3d "${gpus[$slot]}" "${shards[$slot]}" 1 & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for condition in baseline correct; do
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 8
  audit_args=(--selection "$selection" --indices 0-65 --expected-control-mode none \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --minimum-zplusm-acceptance 0.0 --output "$out/${condition}_chain_audit.json")
  video_args=()
  if [[ "$condition" == baseline ]]; then audit_args+=(--expected-policy mtu3d_baseline); else audit_args+=(--expected-policy nav3r_zplusm_mtu3d --require-zplusm --expected-adapter-kind candidate_local_v182 --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")"); fi
  for record in "${records[@]}"; do audit_args+=(--record "$record"); video_args+=(--record "$record"); done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" --output "$out/${condition}_video_audit.json"
done
"$python" "$code/scripts/summarize_zplusm_runtime_v26.py" --record "$out/correct" --output "$out/zplusm_summary.json" >"$out/zplusm_summary.stdout.json"
"$python" "$code/scripts/analyze_objectnav_v187_state_synced_confirmatory66.py" --root "$out" --selection "$selection" --preregistration "$prereg" --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v187 state-synced identity-fresh confirmatory66: PASS\n'
