#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/formal_v30_heldout390_20260816/selection.json"
controller="$runtime/ptv3/objectnav_v170_early_token_srt_fast_three_seed_controller_20260821"
aggregate="$controller/aggregate.json"
training_prereg="$controller/preregistration.json"
task_dir="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
task="$task_dir/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V170_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/v170_early_token_srt_two_scene_r1_20260821}"
indices=200,203

test ! -e "$out"
for file in "$selection" "$aggregate" "$training_prereg" "$task"; do test -s "$file"; done
jq -e '.schema == "nav3r-objectnav-v170-fast-three-seed-aggregate/v1" and .passed == true' "$aggregate" >/dev/null
test "$(jq -er '.split' "$selection")" = val
test "$(jq -er '.episodes[200].scene_id' "$selection")" = yr17PDCnDDW
test "$(jq -er '.episodes[200].episode_id|tostring' "$selection")" = 0
test "$(jq -er '.episodes[200].object_category' "$selection")" = plant
test "$(jq -er '.episodes[203].scene_id' "$selection")" = ziup5kvtCCR
test "$(jq -er '.episodes[203].episode_id|tostring' "$selection")" = 2
test "$(jq -er '.episodes[203].object_category' "$selection")" = tv_monitor
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$training_prereg" "$stage" <<'PY'
import hashlib,json,pathlib,sys
target,selection,aggregate,training_prereg,stage=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
payload={
 'schema':'nav3r-objectnav-v170-two-scene-preregistration/v1',
 'created_before_objectnav_outcomes':True,
 'purpose':'fast chain and online-direction pilot before twelve-scene expansion',
 'split':'official HM3D ObjectNav-v2 val',
 'indices':[200,203],
 'scene_ids':['yr17PDCnDDW','ziup5kvtCCR'],
 'episode_ids':['0','2'],
 'object_categories':['plant','tv_monitor'],
 'episode_selection_rule':'fixed exact episodes absent from the latest 66-episode v155 selection; chosen before v170 ObjectNav outcomes',
 'seeds':[42,123,777],
 'conditions':['baseline','correct'],
 'baseline_runs_once_because_shared_task_adapter_and_environment_are_identical':True,
 'coordinate_and_wrong_scene_controls_deferred_until_positive_online_gain':True,
 'maximum_episode_steps':500,
 'initial_scan_steps':12,
 'videos_required':True,
 'metrics':['SR@0.10m','SR@0.25m','SPL@0.10m','SPL@0.25m','SoftSPL','final_DTG','collision_rate'],
 'expand_to_twelve_scene_gate':(
   'positive pooled mean SR@0.25 or SPL@0.25, or jointly positive SoftSPL and lower final DTG'
 ),
 'selection_sha256':sha(selection),
 'training_aggregate_sha256':sha(aggregate),
 'training_preregistration_sha256':sha(training_prereg),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py',
  'scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh',
  'scripts/analyze_objectnav_v170_two_scene.py',
  'scripts/run_objectnav_v170_two_scene_h100.sh',
  'nav3r/integration/mtu3d_ptv3_early_token_srt_v170.py',
  'third_party/MTU3D/modules/grounding/query_encoder.py',
 ]},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

for seed in 42 123 777; do
  model="$runtime/ptv3/objectnav_v170_early_token_srt_fast_seed${seed}_20260821"
  adapter="$model/best_adapter_v170.pt"
  report="$model/training_report.json"
  for file in "$adapter" "$report"; do test -s "$file"; done
  test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
  test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
done

run_job() {
  local label="$1" policy="$2" gpu="$3" adapter="$4" report="$5" aggregate_report="$6"
  local target="$out/$label"
  OBJECTNAV_V26_CODE_ROOT="$stage" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=val \
  OBJECTNAV_V26_EVAL_ROOT="$target" \
  OBJECTNAV_V26_POINT_CONTROL=none \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V170_FAST_AGGREGATE_REPORT="$aggregate_report" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${label}.log" 2>&1
}

seed42_model="$runtime/ptv3/objectnav_v170_early_token_srt_fast_seed42_20260821"
run_job baseline mtu3d_baseline 4 "$seed42_model/best_adapter_v170.pt" "" "" & p0=$!
run_job seed42_correct nav3r_zplusm_mtu3d 5 "$seed42_model/best_adapter_v170.pt" "$seed42_model/training_report.json" "$aggregate" & p1=$!
seed123_model="$runtime/ptv3/objectnav_v170_early_token_srt_fast_seed123_20260821"
run_job seed123_correct nav3r_zplusm_mtu3d 6 "$seed123_model/best_adapter_v170.pt" "$seed123_model/training_report.json" "$aggregate" & p2=$!
seed777_model="$runtime/ptv3/objectnav_v170_early_token_srt_fast_seed777_20260821"
run_job seed777_correct nav3r_zplusm_mtu3d 7 "$seed777_model/best_adapter_v170.pt" "$seed777_model/training_report.json" "$aggregate" & p3=$!

failed=0
for pid in "$p0" "$p1" "$p2" "$p3"; do
  if ! wait "$pid"; then failed=1; fi
done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v170_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v170 baseline/correct two-scene pilot: COMPLETE\n'
