#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/v56_dev12_scene_disjoint_20260817/selection.json"
correct_root="$runtime/objectnav_hm3d_v2/v171_early_token_ground_dev12_r1_20260821"
controller="$runtime/ptv3/objectnav_v171_early_token_ground_fast_three_seed_controller_20260821"
aggregate="$controller/aggregate.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V171_COORD_ROOT:-$runtime/objectnav_hm3d_v2/v171_early_token_ground_dev12_coordinate_r1_20260821}"
indices=0,1,2,3,4,5,6,7,8,9,10,11

test ! -e "$out"
for file in "$selection" "$correct_root/analysis.json" "$aggregate" "$task"; do test -s "$file"; done
jq -e '.positive_small_gain_gate.passed == true' "$correct_root/analysis.json" >/dev/null
seed="$(jq -er '.predeclared_online_seed_selection.selected_seed' "$aggregate")"
model="$runtime/ptv3/objectnav_v171_early_token_ground_fast_seed${seed}_20260821"
adapter="$model/best_adapter_v171.pt"; report="$model/training_report.json"
for file in "$adapter" "$report"; do test -s "$file"; done
mkdir -p "$out/logs"

"$python" - "$out/preregistration.json" "$selection" "$correct_root/analysis.json" "$aggregate" "$stage" "$seed" <<'PY'
import hashlib,json,pathlib,sys
target,selection,correct,aggregate,stage=map(pathlib.Path,sys.argv[1:6]); seed=int(sys.argv[6])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
payload={
 'schema':'nav3r-objectnav-v171-dev12-coordinate-preregistration/v1',
 'created_before_coordinate_outcomes':True,'selected_seed':seed,
 'split':'official HM3D ObjectNav-v2 val','indices':list(range(12)),
 'condition':'pre_ptv3_axis_scramble','input_features_must_remain_exact':True,
 'coordinates_changed_fraction_minimum':0.99,'ptv3_must_reencode_after_intervention':True,
 'decision_logits_must_equal_baseline':True,'videos_required':True,
 'correct_and_baseline_are_frozen_prior_outcomes_not_rerun':True,
 'selection_sha256':sha(selection),'correct_analysis_sha256':sha(correct),
 'aggregate_sha256':sha(aggregate),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v171_dev12_coordinate.py',
  'scripts/run_objectnav_v171_dev12_coordinate_h100.sh',
  'nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

OBJECTNAV_V26_CODE_ROOT="$stage" OBJECTNAV_V26_EVAL_SELECTION="$selection" \
OBJECTNAV_V26_EVAL_SPLIT=val OBJECTNAV_V26_EVAL_ROOT="$out/coordinate" \
OBJECTNAV_V26_POINT_CONTROL=pre_ptv3_axis_scramble \
OBJECTNAV_V26_TASK_ADAPTER="$task" OBJECTNAV_V26_ADAPTER_REPORT="$report" \
OBJECTNAV_V171_FAST_AGGREGATE_REPORT="$aggregate" \
  bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
    nav3r_zplusm_mtu3d "$adapter" 7 "$indices" rollout \
    >"$out/logs/coordinate.log" 2>&1

"$python" "$stage/scripts/analyze_objectnav_v171_dev12_coordinate.py" \
  --correct-root "$correct_root" --coordinate-root "$out" \
  --preregistration "$out/preregistration.json" --output "$out/analysis.json" \
  >"$out/analysis.stdout.json"
printf 'ObjectNav v171 dev12 pre-PTv3 coordinate control: COMPLETE\n'
