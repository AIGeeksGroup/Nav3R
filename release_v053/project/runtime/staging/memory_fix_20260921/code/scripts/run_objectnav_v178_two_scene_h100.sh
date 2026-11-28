#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
controller="$runtime/ptv3/objectnav_v178_early_quality_three_seed_controller_20260822"
aggregate="$controller/aggregate.json"
training_prereg="$controller/preregistration.json"
task_dir="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
task="$task_dir/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V178_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/v178_early_quality_two_scene_r1_20260822}"
indices=200,203

test ! -e "$out"
for file in "$selection" "$aggregate" "$training_prereg" "$task"; do test -s "$file"; done
jq -e '.schema == "nav3r-objectnav-v178-early-quality-three-seed-aggregate/v1" and .passed == true' "$aggregate" >/dev/null
seed="$(jq -er '.predeclared_online_seed_selection.selected_seed' "$aggregate")"
model="$runtime/ptv3/objectnav_v178_early_quality_seed${seed}_20260822"
adapter="$model/best_adapter_v178.pt"
report="$model/training_report.json"
for file in "$adapter" "$report"; do test -s "$file"; done
test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
test "$(jq -er '.split' "$selection")" = val
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$training_prereg" "$stage" "$seed" <<'PY'
import hashlib,json,pathlib,sys
target,selection,aggregate,training_prereg,stage=map(pathlib.Path,sys.argv[1:6]); seed=int(sys.argv[6])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
episodes=json.loads(selection.read_text(encoding='utf-8'))['episodes']
indices=[200,203]
payload={
 'schema':'nav3r-objectnav-v178-two-scene-preregistration/v1',
 'created_before_objectnav_outcomes':True,
 'split':'official HM3D ObjectNav-v2 val','indices':indices,
 'scene_ids':[str(episodes[i]['scene_id']) for i in indices],
 'selected_seed':seed,
 'seed_selection_rule':'largest scene-disjoint bounded-onpolicy online-action gain, then lower harm',
 'conditions':['baseline','correct'],'initial_scan_steps':12,
 'maximum_episode_steps':500,'videos_required':True,
 'quality_gate_required_inside_layers':[0,1,2],
 'controls_deferred_until_positive_correct_cloud_result':True,
 'expand_gate':'positive SR@0.25 or SPL@0.25, or jointly positive SoftSPL and lower final DTG',
 'selection_sha256':sha(selection),'training_aggregate_sha256':sha(aggregate),
 'training_preregistration_sha256':sha(training_prereg),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v178_two_scene.py',
  'scripts/run_objectnav_v178_two_scene_h100.sh',
  'nav3r/integration/mtu3d_ptv3_early_quality_gate_v178.py',
  'nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py',
  'third_party/MTU3D/modules/grounding/query_encoder.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

run_job() {
  local label="$1" policy="$2" gpu="$3" report_arg="$4" aggregate_arg="$5"
  local target="$out/$label"
  OBJECTNAV_V26_CODE_ROOT="$stage" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report_arg" \
  OBJECTNAV_V178_AGGREGATE_REPORT="$aggregate_arg" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

run_job baseline mtu3d_baseline "${OBJECTNAV_V178_BASELINE_GPU:-4}" "" "" & p0=$!
run_job "seed${seed}_correct" nav3r_zplusm_mtu3d \
  "${OBJECTNAV_V178_CORRECT_GPU:-5}" "$report" "$aggregate" & p1=$!
failed=0
for pid in "$p0" "$p1"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v178_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v178 selected-seed baseline/correct two-scene pilot: COMPLETE\n'
