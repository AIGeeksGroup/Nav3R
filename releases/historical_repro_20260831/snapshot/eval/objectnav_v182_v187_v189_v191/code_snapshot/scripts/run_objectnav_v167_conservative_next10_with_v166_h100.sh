#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v166_joint_action_fusion_20260819"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
aggregate="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_controller_20260819/aggregate_r2_20260820/v166_e2e_oof_aggregate.json"
out="${OBJECTNAV_V167_NEXT10_ROOT:-$runtime/objectnav_hm3d_v2/v167_conservative_external_fold2_next10_with_v166_r1_20260820}"
indices=18,21,33,42,44,45,47,51,58,61
fold=2
candidate_multiplier=0.5
type_multiplier=0.0

test ! -e "$out"
test -s "$selection"
test -s "$aggregate"
test "$(jq -er '.split' "$selection")" = train
jq -e '.formal_hm3d_dev_or_validation_touched == false' "$aggregate" >/dev/null
mkdir -p "$out/logs"

declare -A GPU_BY_JOB=(
  [42_baseline]=4 [42_correct]=5 [42_coordinate]=6 [42_ptv3_zero]=7
  [123_baseline]=5 [123_correct]=6 [123_coordinate]=7 [123_ptv3_zero]=4
  [777_baseline]=6 [777_correct]=7 [777_coordinate]=4 [777_ptv3_zero]=5
  [42_v166]=4 [123_v166]=5 [777_v166]=6
)

"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$stage" "$runtime" <<'PY'
import hashlib,json,pathlib,sys
target,selection_path,aggregate_path,stage,runtime=map(pathlib.Path,sys.argv[1:])
indices=[18,21,33,42,44,45,47,51,58,61]
expected=[
 ('9h5JJxM6E5S','16','plant'),('NGyoyh91xXJ','7583','tv_monitor'),
 ('RTV2n6fXB2w','1988','chair'),('TSJmdttd2GV','5886','plant'),
 ('Jfyvj3xn2aJ','2094','toilet'),('wPLokgvCnuk','4785','bed'),
 ('HxmXPBbFCkH','2264','sofa'),('GTV2Y73Sn5t','5574','plant'),
 ('sX9xad6ULKc','2735','sofa'),('bdp1XNEdvmW','8041','chair'),
]
used_scenes={
 'qgZhhx1MpTi','fRZhp6vWGw7','3CBBjsNkhqW','j6fHrce9pHR',
 'vLpv2VX547B','NtnvZSMK3en','L5QEsaVqwrY','GGBvSFddQgs',
 'qz3829g1Lzf','bHKTDQFJxTw','hWDDQnSDMXb','DoSbsoo4EAg',
 'W9YAR9qcuvN','DNWbUAJYsPy',
}
selection=json.loads(selection_path.read_text())
observed=[]
for index in indices:
 row=selection['episodes'][index]
 scene=str(row['scene_id']).split('/')[-1].split('.')[0]
 observed.append((scene,str(row['episode_id']),str(row['object_category'])))
assert observed==expected, (observed,expected)
assert len({row[0] for row in observed})==len(observed)
assert not ({row[0] for row in observed}&used_scenes)
external_sets=[]
for seed in (42,123,777):
 report=json.loads((runtime/f'ptv3/objectnav_v166_joint_action_e2e_oof_seed{seed}_fold2_20260819/training_report.json').read_text())
 external_sets.append(set(report['external_scenes']))
assert all(all(scene in external for scene,_,_ in observed) for external in external_sets)
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
code_files=[
 'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
 'scripts/run_objectnav_v26_eval_h100.sh',
 'scripts/analyze_objectnav_v166_external_fold0_two_scene.py',
 'scripts/audit_objectnav_v167_conservative_chain.py',
 'scripts/analyze_objectnav_v166_online_chain.py',
 'scripts/analyze_objectnav_v167_vs_v166_same_scene.py',
 'scripts/run_objectnav_v167_conservative_next10_with_v166_h100.sh',
 'nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py',
]
payload={
 'schema':'nav3r-objectnav-v167-conservative-next10-preregistration/v1',
 'role':'fresh_official_train_external_fold_mechanism_expansion_not_formal_efficacy_estimate',
 'split':'official_hm3d_train','external_fold':2,
 'indices':indices,'scene_ids':[x[0] for x in observed],
 'episode_ids':[x[1] for x in observed],
 'object_categories':[x[2] for x in observed],
 'seeds':[42,123,777],
 'primary_conditions':['baseline','correct','pre_ptv3_axis_scramble','ptv3_backbone_zero'],
 'same_scene_secondary_comparator':'original_v166_correct',
 'v167_candidate_multiplier':0.5,'v167_type_multiplier':0.0,
 'candidate_multiplier':0.5,'type_multiplier':0.0,
 'v166_candidate_multiplier':1.0,'v166_type_multiplier':1.0,
 'decision_logits_required_exact_baseline_for_v167':True,
 'multiplier_selection_uses_these_navigation_outcomes':False,
 'maximum_episode_steps':500,'initial_scan_steps':12,'videos_required':True,
 'formal_hm3d_dev_or_validation_touched':False,
 'formal_efficacy_claim_eligible':False,
 'metrics':['SR@0.10m','SR@0.25m','SPL@0.10m','SPL@0.25m','SoftSPL','final_DTG','collision_rate'],
 'continue_gate':{
   'all_three_seeds_v167_correct_minus_baseline_spl_025m_nonnegative':True,
   'at_least_two_seeds_v167_correct_minus_baseline_spl_025m_positive':True,
   'v167_correct_minus_coordinate_spl_025m_mean_positive':True,
   'v167_correct_minus_baseline_sr025_rescue_exceeds_harm':True,
   'v167_ptv3_zero_exact_baseline':True,
   'all_v167_point_decision_logits_exact_baseline':True,
   'v167_coordinate_control_changed_fraction_min_gte':0.99,
   'v167_correct_zplusm_update_acceptance_gte':0.90,
   'v167_correct_depth_error_p90_max_le_m':0.20,
   'all_150_videos_pass_audit':True,
 },
 'v167_vs_v166_same_scene_comparison_is_secondary_descriptive':True,
 'selection_sha256':sha(selection_path),'aggregate_sha256':sha(aggregate_path),
 'code_sha256':{name:sha(stage/name) for name in code_files},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

for seed in 42 123 777; do
  model="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819"
  adapter="$model/best_adapter_v166.pt"
  report="$model/training_report.json"
  task="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
  for file in "$adapter" "$report" "$task"; do test -s "$file"; done
  test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
  test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
done

run_job() {
  local seed="$1" condition="$2" output_group="$3" candidate="$4" type="$5"
  local policy control gpu adapter report task exploratory
  policy=nav3r_zplusm_mtu3d; control=none; exploratory=1
  if [[ "$condition" == baseline ]]; then policy=mtu3d_baseline; exploratory=0; fi
  if [[ "$condition" == coordinate ]]; then control=pre_ptv3_axis_scramble; fi
  if [[ "$condition" == ptv3_zero ]]; then control=ptv3_backbone_zero; fi
  if [[ "$output_group" == v166_original ]]; then
    gpu="${GPU_BY_JOB[${seed}_v166]}"
  else
    gpu="${GPU_BY_JOB[${seed}_${condition}]}"
  fi
  adapter="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/best_adapter_v166.pt"
  report="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/training_report.json"
  task="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
  if [[ "$policy" == mtu3d_baseline ]]; then report=""; fi
  NAV3R_V166_CANDIDATE_MULTIPLIER="$candidate" \
  NAV3R_V166_TYPE_MULTIPLIER="$type" \
  OBJECTNAV_V26_CODE_ROOT="$stage" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" \
  OBJECTNAV_V26_EVAL_SPLIT=train \
  OBJECTNAV_V26_EVAL_ROOT="$out/$output_group/seed${seed}/${condition}" \
  OBJECTNAV_V26_POINT_CONTROL="$control" \
  OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" \
  OBJECTNAV_V166_EXPLORATORY_OOF="$exploratory" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/${output_group}_seed${seed}_${condition}.log" 2>&1
}

pids=(); names=()
for seed in 42 123 777; do
  for condition in baseline correct coordinate ptv3_zero; do
    run_job "$seed" "$condition" v167 "$candidate_multiplier" "$type_multiplier" &
    pids+=("$!"); names+=("v167_seed${seed}_${condition}")
  done
  run_job "$seed" correct v166_original 1.0 1.0 &
  pids+=("$!"); names+=("v166_original_seed${seed}_correct")
done
failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    printf 'v167 next10 job failed: %s\n' "${names[$index]}" >&2
    failed=1
  fi
done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v166_external_fold0_two_scene.py" \
  --root "$out/v167" --preregistration "$out/preregistration.json" \
  --output "$out/v167_analysis.json" >"$out/v167_analysis.stdout.json"
"$python" "$stage/scripts/audit_objectnav_v167_conservative_chain.py" \
  --root "$out/v167" --analysis "$out/v167_analysis.json" \
  --output "$out/v167_chain_and_video_audit.json" --expected-identities 10 \
  --candidate-multiplier 0.5 --type-multiplier 0.0 --audit-videos \
  --require-sr025-rescue-exceeds-harm \
  --require-correct-zplusm-acceptance 0.90 --maximum-correct-depth-p90-m 0.20 \
  >"$out/v167_chain_and_video_audit.stdout.json"
"$python" "$stage/scripts/analyze_objectnav_v166_online_chain.py" \
  --root "$out/v167" --output "$out/v167_chain_audit_generic.json" \
  >"$out/v167_chain_audit_generic.stdout.json"
"$python" "$stage/scripts/analyze_objectnav_v167_vs_v166_same_scene.py" \
  --v167-root "$out/v167" --v166-root "$out/v166_original" \
  --preregistration "$out/preregistration.json" \
  --output "$out/v167_vs_v166_same_scene_analysis.json" \
  >"$out/v167_vs_v166_same_scene_analysis.stdout.json"
printf 'ObjectNav v167 conservative next10 with same-scene original-v166 comparator: COMPLETE\n'
