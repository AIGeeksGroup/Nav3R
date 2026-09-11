#!/usr/bin/env bash
set -uo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
bundle="$runtime/publication/icra2027_v011_new_experiments_20260831"
code="$runtime/staging/e2_failure_diagnostic_short_r1_20260831"
selection="$bundle/configs/v187_identity_fresh66_selection.json"
prereg="$bundle/configs/e2_failure_identity_isolated_reproduction_preregistration_20260831.json"
amendment="$bundle/configs/e2_failure_identity_isolated_reproduction_amendment_r1_20260831.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
mechanism="$runtime/staging/v183_active_class_safe_20260823/evidence/v182_heldout_active_class_risk_analysis.json"
out="$bundle/results/e2_failure_identity_isolated_reproduction_r2"

test ! -e "$out"
for path in "$selection" "$prereg" "$amendment" "$aggregate" "$task" "$adapter" "$report" "$mechanism"; do
  test -s "$path"
done
test "$(sha256sum "$selection" | awk '{print $1}')" = 54e2a4cb43ecb2698bc10dbe35075b9a2a57ebf6f258a2428aa7b7e7997db20b
test "$(sha256sum "$adapter" | awk '{print $1}')" = 39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b
test "$(sha256sum "$task" | awk '{print $1}')" = ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45
jq -e '.created_before_diagnostic_outcomes == true and .failed_selection_index == 43 and .maximum_steps_per_arm == 13' "$prereg" >/dev/null
jq -e '.created_before_r2_outcomes == true and .allowed_short_run.selection_index == "43" and .allowed_short_run.maximum_steps == 13' "$amendment" >/dev/null
jq -e '.episodes[43].identity_sha256 == "02e111f1dc3f44b04dafc49c0324b51eb48ddaba80e9b01c06b9e30f61eeb9e5"' "$selection" >/dev/null

mkdir -p "$out/logs"
cp "$prereg" "$out/preregistration.json"
cp "$amendment" "$out/preregistration_amendment_r1.json"
cp "$selection" "$out/selection.json"
sha256sum "$selection" "$prereg" "$amendment" "$code/scripts/run_mtu3d_objectnav_ab.py" "$code/scripts/run_objectnav_v26_eval_h100.sh" "$0" > "$out/input_sha256s.txt"
date -Is > "$out/launched_at.txt"

run_arm() {
  local schedule="$1"
  local target="$out/$schedule"
  set +e
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=1 \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE="$schedule" \
  OBJECTNAV_V26_MAX_STEPS=13 \
  OBJECTNAV_V26_E2_FAILURE_DIAGNOSTIC_SHORT=1 \
  OBJECTNAV_V26_CUDA_VISIBLE_DEVICES=2,7 \
  OBJECTNAV_V26_HABITAT_GPU_INDEX=1 \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" 2 43 run \
      >"$out/logs/${schedule}.log" 2>&1
  local status=$?
  set -e
  printf '%s\t%s\n' "$schedule" "$status" >> "$out/exit_status.tsv"
}

set -e
run_arm every_observation
run_arm defer_commit_until_translation
date -Is > "$out/completed_at.txt"
cat "$out/exit_status.tsv"
