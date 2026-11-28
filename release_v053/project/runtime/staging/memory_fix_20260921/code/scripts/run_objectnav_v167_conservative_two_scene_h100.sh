#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v166_joint_action_fusion_20260819"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
aggregate="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_controller_20260819/aggregate_r2_20260820/v166_e2e_oof_aggregate.json"
out="${OBJECTNAV_V167_PILOT_ROOT:-$runtime/objectnav_hm3d_v2/v167_conservative_external_fold2_two_scene_three_seed_r1_20260820}"
indices=13,14
fold=2
candidate_multiplier=0.5
type_multiplier=0.0

test ! -e "$out"
test -s "$selection"
test -s "$aggregate"
test "$(jq -er '.split' "$selection")" = train
test "$(jq -er '.episodes[13].scene_id' "$selection")" = W9YAR9qcuvN
test "$(jq -er '.episodes[14].scene_id' "$selection")" = DNWbUAJYsPy
jq -e '.formal_hm3d_dev_or_validation_touched == false' "$aggregate" >/dev/null
mkdir -p "$out/logs"

declare -A GPU_BY_JOB=(
  [42_baseline]=4 [42_correct]=5 [42_coordinate]=6 [42_ptv3_zero]=7
  [123_baseline]=5 [123_correct]=6 [123_coordinate]=7 [123_ptv3_zero]=4
  [777_baseline]=6 [777_correct]=7 [777_coordinate]=4 [777_ptv3_zero]=5
)

"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$stage" <<'PY'
import hashlib,json,pathlib,sys
target,selection,aggregate,stage=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
payload={
 'schema':'nav3r-objectnav-v167-conservative-two-scene-preregistration/v1',
 'role':'fresh_official_train_external_fold_mechanism_pilot_not_formal_efficacy_estimate',
 'split':'official_hm3d_train','external_fold':2,
 'indices':[13,14],'scene_ids':['W9YAR9qcuvN','DNWbUAJYsPy'],
 'episode_ids':['1919','5544'],'object_categories':['plant','toilet'],
 'seeds':[42,123,777],
 'conditions':['baseline','correct','pre_ptv3_axis_scramble','ptv3_backbone_zero'],
 'candidate_multiplier':0.5,'type_multiplier':0.0,
 'decision_logits_required_exact_baseline':True,
 'candidate_multiplier_source':'official-train inner-selection preservation history, fixed before these outcomes',
 'maximum_episode_steps':500,'initial_scan_steps':12,'videos_required':True,
 'formal_hm3d_dev_or_validation_touched':False,
 'formal_efficacy_claim_eligible':False,
 'metrics':['SR@0.10m','SR@0.25m','SPL@0.10m','SPL@0.25m','SoftSPL','final_DTG','collision_rate'],
 'continue_gate':{
   'all_three_seeds_correct_minus_baseline_spl_025m_nonnegative':True,
   'at_least_two_seeds_correct_minus_baseline_spl_025m_positive':True,
   'correct_minus_coordinate_spl_025m_mean_positive':True,
   'ptv3_zero_exact_baseline':True,
   'all_point_conditions_decision_logits_exact_baseline':True,
 },
 'selection_sha256':sha(selection),'aggregate_sha256':sha(aggregate),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v166_external_fold0_two_scene.py',
  'scripts/run_objectnav_v167_conservative_two_scene_h100.sh',
  'nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

for seed in 42 123 777; do
  model="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819"
  adapter="$model/best_adapter_v166.pt"
  report="$model/training_report.json"
  task="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
  for file in "$adapter" "$report" "$task"; do test -s "$file"; done
  jq -e '(.external_scenes | index("W9YAR9qcuvN") != null) and (.external_scenes | index("DNWbUAJYsPy") != null)' "$report" >/dev/null
  test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
  test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
done

run_job() {
  local seed="$1" condition="$2" policy control gpu adapter report task exploratory
  policy=nav3r_zplusm_mtu3d; control=none; exploratory=1
  if [[ "$condition" == baseline ]]; then policy=mtu3d_baseline; exploratory=0; fi
  if [[ "$condition" == coordinate ]]; then control=pre_ptv3_axis_scramble; fi
  if [[ "$condition" == ptv3_zero ]]; then control=ptv3_backbone_zero; fi
  gpu="${GPU_BY_JOB[${seed}_${condition}]}"
  adapter="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/best_adapter_v166.pt"
  report="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/training_report.json"
  task="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
  if [[ "$policy" == mtu3d_baseline ]]; then report=""; fi
  NAV3R_V166_CANDIDATE_MULTIPLIER="$candidate_multiplier" \
  NAV3R_V166_TYPE_MULTIPLIER="$type_multiplier" \
  OBJECTNAV_V26_CODE_ROOT="$stage" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=train \
  OBJECTNAV_V26_EVAL_ROOT="$out/seed${seed}/${condition}" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V166_EXPLORATORY_OOF="$exploratory" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/seed${seed}_${condition}.log" 2>&1
}

pids=(); names=()
for seed in 42 123 777; do
  for condition in baseline correct coordinate ptv3_zero; do
    run_job "$seed" "$condition" &
    pids+=("$!"); names+=("seed${seed}_${condition}")
  done
done
failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    printf 'v167 conservative two-scene job failed: %s\n' "${names[$index]}" >&2
    failed=1
  fi
done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v166_external_fold0_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" \
  --output "$out/analysis.json" >"$out/analysis.stdout.json"
printf 'ObjectNav v167 conservative fold2 two-scene three-seed pilot: COMPLETE\n'
