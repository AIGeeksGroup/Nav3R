#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/runtime/staging/v183_active_class_safe_20260823/code"
evidence="$root/runtime/staging/v183_active_class_safe_20260823/evidence"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$evidence/v184_confirmatory66_selection.json"
mechanism="$evidence/v182_heldout_active_class_risk_analysis.json"
aggregate="$runtime/ptv3/v182_layer34_quality_20260823/v182_three_seed_aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
model="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823"
adapter="$model/best_adapter_v182.pt"
report="$model/training_report.json"
out="${OBJECTNAV_V186_SMOKE_ROOT:-$runtime/objectnav_hm3d_v2/v186_state_synced_scheduler_smoke_r1_20260823}"

test ! -e "$out"
for file in "$selection" "$mechanism" "$aggregate" "$task" "$adapter" "$report"; do test -s "$file"; done
mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"
cp "$evidence/v186_state_synced_smoke_preregistration.json" "$out/preregistration.json"

run_job() {
  local label="$1" control="$2" gpu="$3" shared="$4" schedule="$5"
  local target="$out/$label/gpu${gpu}"
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152="$shared" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE="$schedule" \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" 0-1 rollout \
      >"$out/logs/${label}.log" 2>&1
}

run_job historical_correct none 4 1 every_observation & p0=$!
run_job state_synced_correct none 5 1 defer_commit_until_translation & p1=$!
run_job state_synced_coordinate pre_ptv3_axis_scramble 6 0 defer_commit_until_translation & p2=$!
wait "$p0"; wait "$p1"; wait "$p2"

"$python" "$code/scripts/audit_objectnav_v186_state_synced_smoke.py" \
  --root "$out" --selection "$selection" --output "$out/smoke_audit.json" \
  >"$out/smoke_audit.stdout.json"
for condition in historical_correct state_synced_correct state_synced_coordinate; do
  "$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
    --record "$out/$condition" --output "$out/${condition}_zplusm_summary.json" \
    >"$out/${condition}_zplusm_summary.stdout.json"
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  args=(); for record in "${records[@]}"; do args+=(--record "$record"); done
  "$python" "$code/scripts/audit_navigation_videos_v30.py" "${args[@]}" \
    --output "$out/${condition}_video_audit.json"
done
printf 'ObjectNav v186 state-synchronized ZPlusM smoke: PASS\n'
