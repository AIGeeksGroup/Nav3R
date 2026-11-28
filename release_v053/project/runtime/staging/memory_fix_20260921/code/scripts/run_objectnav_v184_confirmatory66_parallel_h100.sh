#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v183_active_class_safe_20260823/code"
evidence="$root/runtime/staging/v183_active_class_safe_20260823/evidence"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$evidence/v184_confirmatory66_selection.json"
prereg="$evidence/v184_objectnav_confirmatory66_preregistration.json"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
out="${OBJECTNAV_V184_ROOT:-$runtime/objectnav_hm3d_v2/v184_active_class_safe_confirmatory66_r1_20260823}"

test ! -e "$out"
for file in "$selection" "$prereg" "$mechanism" "$aggregate" "$task" "$adapter" "$report"; do
  test -s "$file"
done
jq -e '
  .schema == "nav3r-hm3d-objectnav-selection/v184-confirmatory66" and
  .split == "val" and .episode_count == 66 and .unique_scene_count == 14 and
  .freshness_scope == "episode_identity_only_not_scene_pristine" and
  .navigation_metrics_read_or_used == false and
  .navigation_metric_fields_copied_to_output == false and
  (.category_counts | to_entries | all(.value == 11)) and
  .selection_sha256 == "2fa2a342ccf3130e68b5f7d06c1e06b33a6d8e14a97a8fce7184b34ded0162ae"
' "$selection" >/dev/null
jq -e '
  .schema == "nav3r-objectnav-v184-confirmatory66-preregistration/v1" and
  .created_before_objectnav_outcomes == true and
  .conditions == ["baseline", "correct", "pre_ptv3_axis_scramble"] and
  .episode_count == 66 and .scene_count == 14 and
  .selection_internal_sha256 == "2fa2a342ccf3130e68b5f7d06c1e06b33a6d8e14a97a8fce7184b34ded0162ae" and
  .zero_control_scope == "same_process_same_candidate_snapshot_every_point_decision"
' "$prereg" >/dev/null
jq -e '.passed == true and .predeclared_online_seed_selection.selected_seed == 123' "$aggregate" >/dev/null
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"

"$python" - "$code" "$prereg" <<'PY'
import hashlib,json,pathlib,sys
code=pathlib.Path(sys.argv[1]); prereg=pathlib.Path(sys.argv[2])
payload=json.loads(prereg.read_text(encoding='utf-8'))
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for name,expected in payload['code_sha256'].items():
    actual=sha(code/name)
    if actual != expected:
        raise SystemExit(f'code SHA drift for {name}: {actual} != {expected}')
PY

mkdir -p "$out/logs"
cp "$prereg" "$out/preregistration.json"
cp "$selection" "$out/selection.json"

run_job() {
  local label="$1" policy="$2" control="$3" shared="$4" gpu="$5" indices="$6" active="$7"
  local target="$out/$label/gpu${gpu}" mechanism_arg="" report_arg="" aggregate_arg=""
  if [[ "$active" == 1 ]]; then
    mechanism_arg="$mechanism"
    report_arg="$report"
    aggregate_arg="$aggregate"
  fi
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$shared" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate_arg" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE="$active" \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism_arg" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}_gpu${gpu}.log" 2>&1
}

gpus=(4 5 6 7)
ranges=(0-16 17-33 34-49 50-65)
pids=()
for slot in "${!gpus[@]}"; do
  gpu="${gpus[$slot]}"; indices="${ranges[$slot]}"
  run_job baseline mtu3d_baseline none 0 "$gpu" "$indices" 0 & pids+=("$!")
  run_job correct nav3r_zplusm_mtu3d none 1 "$gpu" "$indices" 1 & pids+=("$!")
  run_job coordinate nav3r_zplusm_mtu3d pre_ptv3_axis_scramble 0 "$gpu" "$indices" 1 & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

for condition in baseline correct coordinate; do
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 4
  expected_control=none
  if [[ "$condition" == coordinate ]]; then expected_control=pre_ptv3_axis_scramble; fi
  audit_args=(--selection "$selection" --indices 0-65 --expected-control-mode "$expected_control" \
    --expected-zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --minimum-zplusm-acceptance 0.0 --output "$out/${condition}_chain_audit.json")
  video_args=()
  if [[ "$condition" == baseline ]]; then
    audit_args+=(--expected-policy mtu3d_baseline)
  else
    audit_args+=(--expected-policy nav3r_zplusm_mtu3d --require-zplusm \
      --expected-adapter-kind candidate_local_v182 \
      --expected-adapter-sha256 "$(jq -er '.adapter_checkpoint_sha256' "$report")")
  fi
  for record in "${records[@]}"; do
    audit_args+=(--record "$record")
    video_args+=(--record "$record")
  done
  "$python" "$code/scripts/audit_objectnav_v26_ggf_chain.py" "${audit_args[@]}"
  "$python" "$code/scripts/audit_navigation_videos_v30.py" "${video_args[@]}" \
    --output "$out/${condition}_video_audit.json"
done

"$python" "$code/scripts/analyze_objectnav_v184_confirmatory66.py" \
  --root "$out" --selection "$selection" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
jq -e '.schema == "nav3r-objectnav-v184-confirmatory66-analysis/v1"' "$out/analysis.json" >/dev/null
printf 'ObjectNav v184 fresh confirmatory66 panel: COMPLETE status=%s\n' "$(jq -r '.status' "$out/analysis.json")"
