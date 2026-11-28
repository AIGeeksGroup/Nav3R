#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v166_joint_action_fusion_20260819"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
aggregate="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_controller_20260819/aggregate_r2_20260820/v166_e2e_oof_aggregate.json"
out="${OBJECTNAV_V166_NEXT10_ROOT:-$runtime/objectnav_hm3d_v2/v166_external_next10_three_seed_r1_20260820}"

test ! -e "$out"
mkdir -p "$out/logs"
test "$(jq -er '.split' "$selection")" = train
jq -e '.formal_hm3d_dev_or_validation_touched == false' "$aggregate" >/dev/null

# Fixed before execution: the next ten entries immediately following the two-scene pilot.
declare -A INDICES_BY_FOLD=([0]=6 [1]=3,9,10 [2]=5,7,11 [3]=4,8 [4]=12)
declare -A GPU_BY_PIPELINE=(
  [42_baseline]=4 [42_correct]=5 [42_coordinate]=6 [42_ptv3_zero]=7
  [123_baseline]=5 [123_correct]=6 [123_coordinate]=7 [123_ptv3_zero]=4
  [777_baseline]=6 [777_correct]=7 [777_coordinate]=4 [777_ptv3_zero]=5
)

"$python" - "$out/preregistration.json" "$selection" "$aggregate" "$stage" <<'PY'
import hashlib,json,pathlib,sys
target,selection_path,aggregate,stage=map(pathlib.Path,sys.argv[1:])
selection=json.loads(selection_path.read_text()); indices=list(range(3,13))
fold_by_index={3:1,4:3,5:2,6:0,7:2,8:3,9:1,10:1,11:2,12:4}
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
episodes=[]
for index in indices:
 e=selection['episodes'][index]
 episodes.append({'index':index,'scene_id':e['scene_id'],'episode_id':str(e['episode_id']),'object_category':e['object_category'],'external_fold':fold_by_index[index]})
assert len({e['scene_id'] for e in episodes})==10
assert set(e['object_category'] for e in episodes)=={'bed','chair','plant','sofa','toilet','tv_monitor'}
payload={
 'schema':'nav3r-objectnav-v166-external-next10-preregistration/v1',
 'role':'expanded_exploratory_closed_loop_external_fold_pilot_not_formal_validation',
 'split':'official_hm3d_train','indices':indices,'episodes':episodes,
 'seeds':[42,123,777],
 'conditions':['baseline','correct','pre_ptv3_axis_scramble','ptv3_backbone_zero'],
 'maximum_episode_steps':500,'initial_scan_steps':12,'videos_required':True,
 'formal_hm3d_dev_or_validation_touched':False,'formal_efficacy_claim_eligible':False,
 'metrics':['SR@0.10m','SR@0.25m','SPL@0.10m','SPL@0.25m','SoftSPL','final_DTG','collision_rate'],
 'uncertainty':'scene-cluster bootstrap over ten unique scenes after averaging seeds',
 'selection_rule':'fixed contiguous indices 3..12 before execution; no outcome-based episode selection',
 'selection_sha256':sha(selection_path),'aggregate_sha256':sha(aggregate),
 'code_sha256':{name:sha(stage/name) for name in [
  'scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
  'scripts/run_objectnav_v26_eval_h100.sh','scripts/analyze_objectnav_v166_external_fold0_two_scene.py',
  'nav3r/integration/mtu3d_ptv3_joint_action_fusion_v166.py']},
}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

for seed in 42 123 777; do
  for fold in 0 1 2 3 4; do
    report="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/training_report.json"
    adapter="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/best_adapter_v166.pt"
    task="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
    for file in "$report" "$adapter" "$task"; do test -s "$file"; done
    test "$(sha256sum "$adapter" | awk '{print $1}')" = "$(jq -er '.adapter_checkpoint_sha256' "$report")"
    test "$(sha256sum "$task" | awk '{print $1}')" = "$(jq -er '.shared_task_adapter_checkpoint_sha256' "$report")"
    IFS=, read -ra fold_indices <<<"${INDICES_BY_FOLD[$fold]}"
    for index in "${fold_indices[@]}"; do
      scene=$(jq -er ".episodes[$index].scene_id" "$selection")
      jq -e --arg scene "$scene" '.external_scenes | index($scene) != null' "$report" >/dev/null
    done
  done
done

run_fold() {
  local seed="$1" condition="$2" fold="$3" gpu="$4" policy control exploratory adapter report task indices
  policy=nav3r_zplusm_mtu3d; control=none; exploratory=1
  if [[ "$condition" == baseline ]]; then policy=mtu3d_baseline; exploratory=0; fi
  if [[ "$condition" == coordinate ]]; then control=pre_ptv3_axis_scramble; fi
  if [[ "$condition" == ptv3_zero ]]; then control=ptv3_backbone_zero; fi
  indices="${INDICES_BY_FOLD[$fold]}"
  adapter="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/best_adapter_v166.pt"
  report="$runtime/ptv3/objectnav_v166_joint_action_e2e_oof_seed${seed}_fold${fold}_20260819/training_report.json"
  task="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed${seed}_fold${fold}_20260819/v132/best_objectnav_task_adapter.pt"
  if [[ "$condition" == baseline ]]; then report=""; fi
  OBJECTNAV_V26_CODE_ROOT="$stage" \
  OBJECTNAV_V26_EVAL_SELECTION="$selection" OBJECTNAV_V26_EVAL_SPLIT=train \
  OBJECTNAV_V26_EVAL_ROOT="$out/seed${seed}/${condition}/fold${fold}" \
  OBJECTNAV_V26_POINT_CONTROL="$control" OBJECTNAV_V26_TASK_ADAPTER="$task" \
  OBJECTNAV_V26_ADAPTER_REPORT="$report" OBJECTNAV_V166_EXPLORATORY_OOF="$exploratory" \
    bash "$stage/scripts/run_objectnav_v26_eval_h100.sh" \
      "$policy" "$adapter" "$gpu" "$indices" rollout \
      >"$out/logs/seed${seed}_${condition}_fold${fold}.log" 2>&1
}

run_pipeline() {
  local seed="$1" condition="$2" gpu="$3"
  # Fold order is fixed and identical across arms; each load is reused for every episode in that fold.
  for fold in 0 1 2 3 4; do run_fold "$seed" "$condition" "$fold" "$gpu"; done
}

pids=(); names=()
for seed in 42 123 777; do
  for condition in baseline correct coordinate ptv3_zero; do
    gpu="${GPU_BY_PIPELINE[${seed}_${condition}]}"
    run_pipeline "$seed" "$condition" "$gpu" &
    pids+=("$!"); names+=("seed${seed}_${condition}")
  done
done
failed=0
for index in "${!pids[@]}"; do
  if ! wait "${pids[$index]}"; then
    printf 'v166 next10 pipeline failed: %s\n' "${names[$index]}" >&2
    failed=1
  fi
done
test "$failed" -eq 0

"$python" "$stage/scripts/analyze_objectnav_v166_external_fold0_two_scene.py" \
  --root "$out" --preregistration "$out/preregistration.json" --output "$out/analysis.json" \
  >"$out/analysis.stdout.json"
printf 'ObjectNav v166 external next10 three-seed pilot: COMPLETE\n'
