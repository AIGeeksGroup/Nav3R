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
baseline="$runtime/objectnav_hm3d_v2/v184_active_class_safe_confirmatory66_r1_20260823/baseline"
out="${OBJECTNAV_V186_DEV_ROOT:-$runtime/objectnav_hm3d_v2/v186_state_synced_scheduler_dev24_r1_20260823}"
indices="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,18,19,21,22,23,24,27,29,32"

test ! -e "$out"
for file in "$selection" "$mechanism" "$aggregate" "$task" "$adapter" "$report"; do test -s "$file"; done
test -d "$baseline"
mkdir -p "$out/logs"
cp "$selection" "$out/source_selection.json"
cp "$evidence/v186_state_synced_dev24_preregistration.json" "$out/preregistration.json"

run_shard() {
  local label="$1" gpu="$2" shard_indices="$3"
  local target="$out/correct/$label"
  OBJECTNAV_V26_CODE_ROOT="$code" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_SHARED_COUNTERFACTUAL_AUDIT_V152=1 \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V182_AGGREGATE_REPORT="$aggregate" \
  OBJECTNAV_V183_ACTIVE_CLASS_SAFE=1 \
  OBJECTNAV_V183_MECHANISM_REPORT="$mechanism" \
  OBJECTNAV_V26_ZPLUSM_UPDATE_SCHEDULE=defer_commit_until_translation \
    bash "$code/scripts/run_objectnav_v26_eval_h100.sh" \
      nav3r_zplusm_mtu3d "$adapter" "$gpu" "$shard_indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

run_shard gpu4a 4 0,1,2 & p0=$!
run_shard gpu4b 4 3,4,5 & p1=$!
run_shard gpu5a 5 6,7,8 & p2=$!
run_shard gpu5b 5 9,10,11 & p3=$!
run_shard gpu6a 6 12,13,14 & p4=$!
run_shard gpu6b 6 18,19,21 & p5=$!
run_shard gpu7a 7 22,23,24 & p6=$!
run_shard gpu7b 7 27,29,32 & p7=$!
for pid in "$p0" "$p1" "$p2" "$p3" "$p4" "$p5" "$p6" "$p7"; do wait "$pid"; done

# Always complete reconstruction and video post-processing before the
# fail-closed performance/quality gate, so a true gate failure remains fully
# diagnosable without rerunning expensive navigation episodes.
"$python" "$code/scripts/summarize_zplusm_runtime_v26.py" \
  --record "$out/correct" --output "$out/zplusm_summary.json" \
  >"$out/zplusm_summary.stdout.json"
mapfile -t records < <(find "$out/correct" -type f -name 'records_*.jsonl' | sort)
args=(); for record in "${records[@]}"; do args+=(--record "$record"); done
"$python" "$code/scripts/audit_navigation_videos_v30.py" "${args[@]}" \
  --output "$out/video_audit.json"
"$python" "$code/scripts/analyze_objectnav_v186_state_synced_dev24.py" \
  --new-root "$out" --baseline-root "$baseline" --selection "$selection" \
  --indices "$indices" --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v186 state-synchronized ZPlusM dev24: PASS\n'
