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
out="${OBJECTNAV_V184_SMOKE_ROOT:-$runtime/objectnav_hm3d_v2/v184_active_class_safe_smoke_r1_20260823}"

test ! -e "$out"
for file in "$selection" "$mechanism" "$aggregate" "$task" "$adapter" "$report"; do test -s "$file"; done
mkdir -p "$out/logs"
cp "$selection" "$out/selection.json"

run_job() {
  local label="$1" policy="$2" control="$3" shared="$4" gpu="$5" active="$6"
  local target="$out/$label/gpu${gpu}" mechanism_arg="" report_arg="" aggregate_arg=""
  if [[ "$active" == 1 ]]; then
    mechanism_arg="$mechanism"; report_arg="$report"; aggregate_arg="$aggregate"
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
      "$policy" "$adapter" "$gpu" 0-1 rollout >"$out/logs/${label}.log" 2>&1
}

run_job baseline mtu3d_baseline none 0 4 0 & p0=$!
run_job correct nav3r_zplusm_mtu3d none 1 5 1 & p1=$!
run_job coordinate nav3r_zplusm_mtu3d pre_ptv3_axis_scramble 0 6 1 & p2=$!
wait "$p0"; wait "$p1"; wait "$p2"

"$python" "$code/scripts/audit_objectnav_v184_smoke.py" \
  --root "$out" --selection "$selection" --output "$out/smoke_audit.json" \
  >"$out/smoke_audit.stdout.json"
for condition in baseline correct coordinate; do
  mapfile -t records < <(find "$out/$condition" -type f -name 'records_*.jsonl' | sort)
  test "${#records[@]}" -eq 1
  args=()
  for record in "${records[@]}"; do args+=(--record "$record"); done
  "$python" "$code/scripts/audit_navigation_videos_v30.py" "${args[@]}" \
    --output "$out/${condition}_video_audit.json"
done
printf 'ObjectNav v184 architecture/runtime smoke: PASS\n'
