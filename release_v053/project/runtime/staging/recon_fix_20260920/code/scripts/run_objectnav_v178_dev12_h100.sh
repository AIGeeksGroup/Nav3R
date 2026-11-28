#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
panel="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817"
selection="$panel/selection.json"
partition="$panel/partition_audit.json"
controller="$runtime/ptv3/objectnav_v178_early_quality_three_seed_controller_20260822"
aggregate="$controller/aggregate.json"
training_prereg="$controller/preregistration.json"
task_dir="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
task="$task_dir/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V178_DEV12_ROOT:-$runtime/objectnav_hm3d_v2/v178_early_quality_dev12_r1_20260822}"
indices=0,1,2,3,4,5,6,7,8,9,10,11

test ! -e "$out"
for file in "$selection" "$partition" "$aggregate" "$training_prereg" "$task"; do test -s "$file"; done
jq -e '.schema == "nav3r-objectnav-v178-early-quality-three-seed-aggregate/v1" and .passed == true' "$aggregate" >/dev/null
jq -e '.status == "pass" and .development_episode_count == 12 and .development_scene_count == 12' "$partition" >/dev/null
seed="$(jq -er '.predeclared_online_seed_selection.selected_seed' "$aggregate")"
model="$runtime/ptv3/objectnav_v178_early_quality_seed${seed}_20260822"
adapter="$model/best_adapter_v178.pt"
report="$model/training_report.json"
for file in "$adapter" "$report"; do test -s "$file"; done
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$partition" "$aggregate" "$training_prereg" "$stage" "$seed" <<'PY'
import hashlib,json,pathlib,sys
target,selection,partition,aggregate,training_prereg,stage=map(pathlib.Path,sys.argv[1:7]); seed=int(sys.argv[7])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
payload={
 'schema':'nav3r-objectnav-v178-dev12-preregistration/v1',
 'created_before_navigation_outcomes':True,
 'role':'fixed_12_scene_development_direction_test_not_final_hidden_test_claim',
 'split':'official HM3D ObjectNav-v2 val','indices':list(range(12)),
 'selected_seed':seed,
 'seed_selection_rule':'largest scene-disjoint bounded-onpolicy online-action gain, then lower harm',
 'conditions':['baseline','correct'],'initial_scan_steps':12,'maximum_episode_steps':500,
 'videos_required':True,'video_count_expected':24,
 'quality_gate_required_inside_layers':[0,1,2],
 'controls_deferred_until_positive_correct_cloud_result':True,
 'positive_small_gain_gate':'positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL and lower final DTG',
 'bootstrap_ci_reported_not_hard_gate':True,
 'selection_sha256':sha(selection),'partition_sha256':sha(partition),
 'training_aggregate_sha256':sha(aggregate),'training_preregistration_sha256':sha(training_prereg),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v178_dev12.py',
  'scripts/run_objectnav_v178_dev12_h100.sh',
  'nav3r/integration/mtu3d_ptv3_early_quality_gate_v178.py',
  'nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py',
  'third_party/MTU3D/modules/grounding/query_encoder.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

run_job() {
  local label="$1" policy="$2" gpu="$3" report_arg="$4" aggregate_arg="$5"
  OBJECTNAV_V26_CODE_ROOT="$stage" OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val OBJECTNAV_V26_EVAL_ROOT="$out/$label" \
  OBJECTNAV_V26_POINT_CONTROL=none OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V178_AGGREGATE_REPORT="$aggregate_arg" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

run_job baseline mtu3d_baseline "${OBJECTNAV_V178_BASELINE_GPU:-6}" "" "" & p0=$!
run_job "seed${seed}_correct" nav3r_zplusm_mtu3d \
  "${OBJECTNAV_V178_CORRECT_GPU:-5}" "$report" "$aggregate" & p1=$!
failed=0
for pid in "$p0" "$p1"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v178_dev12.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v178 fixed dev12 baseline/correct: COMPLETE\n'
