#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
source_selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
smoke="$runtime/objectnav_hm3d_v2/v172_v171_onpolicy_capture_smoke_r4_20260821/smoke_report.json"
aggregate="$runtime/ptv3/objectnav_v171_early_token_ground_fast_three_seed_controller_20260821/aggregate.json"
adapter="$runtime/ptv3/objectnav_v171_early_token_ground_fast_seed42_20260821/best_adapter_v171.pt"
report="$runtime/ptv3/objectnav_v171_early_token_ground_fast_seed42_20260821/training_report.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V172_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/v172_v171_onpolicy_capture_train240_r1_20260821}"
selection="$out/train_selection240.json"
scene_root="$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d"
episode_count=240
shard_count=16

test ! -e "$out"
for file in "$source_selection" "$smoke" "$aggregate" "$adapter" "$report" "$task"; do
  test -s "$file"
done
jq -e '.status == "passed" and .teacher_used_to_control_rollout == false and .goal_coordinates_in_cache_or_labels == false' "$smoke" >/dev/null
jq -e '.passed == true and .predeclared_online_seed_selection.selected_seed == 42' "$aggregate" >/dev/null
mkdir -p "$out/decision_caches" "$out/logs"

"$driver" - "$source_selection" "$selection" "$out/preregistration.json" "$smoke" "$stage" <<'PY'
import collections,hashlib,json,pathlib,sys
source_path,selection_path,prereg_path,smoke_path,stage_path=map(pathlib.Path,sys.argv[1:])
source=json.load(open(source_path,encoding='utf-8'))
rows=list(source['episodes'][:240])
assert len(source['episodes'])==600 and len(rows)==240
assert len({str(r['identity_sha256']) for r in rows})==240
payload={k:v for k,v in source.items() if k not in {'episodes','selection_sha256','episode_count','unique_scene_count','category_counts'}}
payload.update({
 'schema':'nav3r-hm3d-objectnav-selection/v172-v171-onpolicy-train240',
 'role':'official_hm3d_train_only_v171_onpolicy_training_capture',
 'selection_rule':'first_240_of_preexisting_official600_selection_before_collection_outcomes',
 'episode_count':240,'unique_scene_count':len({r['scene_id'] for r in rows}),
 'category_counts':dict(sorted(collections.Counter(r['object_category'] for r in rows).items())),
 'episodes':rows,
})
assert payload['unique_scene_count']==145
assert payload['category_counts']=={'bed':40,'chair':41,'plant':39,'sofa':38,'toilet':41,'tv_monitor':41}
canonical=json.dumps(payload,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
payload['selection_sha256']=hashlib.sha256(canonical).hexdigest()
selection_path.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
code_files=[
 'scripts/run_mtu3d_objectnav_ab.py','scripts/mtu3d_objectnav_worker.py',
 'scripts/merge_online_teacher_labels_v30.py','scripts/audit_online_candidate_cache_v26.py',
 'scripts/run_objectnav_v172_v171_onpolicy_capture_240_h100.sh',
]
prereg={
 'schema':'nav3r-objectnav-v172-v171-onpolicy-capture-preregistration/v1',
 'created_before_collection_outcomes':True,
 'purpose':'collect frozen-v171 on-policy official-HM3D-train states to repair baseline-rollout covariate shift',
 'split':'official HM3D ObjectNav-v2 train only','episode_count':240,'scene_count':145,
 'category_counts':payload['category_counts'],'collector':'frozen selected v171 seed42',
 'teacher_timing':'computed after the deployed decision and never used to control rollout',
 'goal_coordinates_available_to_policy_or_cache':False,
 'parallelism':{'gpu_indices':[4,5,6,7],'processes_per_gpu':4,'shard_count':16,'episodes_per_shard':15},
 'source_selection_sha256':sha(source_path),'selection_sha256':sha(selection_path),
 'smoke_report_sha256':sha(smoke_path),
 'code_sha256':{p:sha(stage_path/p) for p in code_files},
}
prereg_path.write_text(json.dumps(prereg,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
PY

"$driver" - "$selection" "$scene_root" <<'PY'
import json,pathlib,sys
selection=json.load(open(sys.argv[1],encoding='utf-8')); root=pathlib.Path(sys.argv[2])
for scene in sorted({str(row['scene_id']) for row in selection['episodes']}):
 glb=list(root.rglob(f'{scene}.basis.glb'))
 nav=list(root.rglob(f'{scene}.basis.navmesh'))
 assert len(glb)==1 and len(nav)==1,(scene,glb,nav)
print(json.dumps({'asset_preflight':'passed','scene_count':145}))
PY

if [[ "${OBJECTNAV_V172_PREFLIGHT_ONLY:-0}" == "1" ]]; then
  printf 'ObjectNav v172 v171-on-policy capture240 preflight: PASS\n'
  exit 0
fi

run_one() {
  local gpu="$1" shard_index="$2" indices="$3"
  local shard="$out/shard${shard_index}"
  mkdir -p "$shard"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$stage:$root/code" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet \
  HF_HOME="$runtime/physbench_envs/hf_home" TRANSFORMERS_CACHE="$runtime/physbench_envs/hf_home/hub" \
  TORCH_HOME="$runtime/physbench_envs/torch_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false "$driver" "$stage/scripts/run_mtu3d_objectnav_ab.py" \
    --root "$stage" \
    --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --scene-root "$scene_root" \
    --split train --selection "$selection" --episode-count "$episode_count" \
    --maximum-episodes-per-scene 100 --selection-seed 20260821 \
    --selection-candidates-per-category 0 --gpu-index 0 \
    --maximum-navmesh-snap-m inf --maximum-navmesh-horizontal-snap-m 0.0001 \
    --navmesh-alignment-audit-m 0.0001 --maximum-initial-scan-displacement-m 0.0001 \
    --output-root "$shard" --policy nav3r_zplusm_mtu3d --indices "$indices" \
    --candidate-local-control-mode none --sensor-width 360 --sensor-height 640 --hfov-deg 42 \
    --max-steps 500 --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
    --zplusm-reconstruction-window 2 \
    --zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --decision-interval 0 --observation-window 8 --success-distance 0.10 \
    --move-forward-step 0.25 --minimum-forward-displacement 0.05 \
    --navigation-turn-degrees 30 --turn-threshold-deg 16 --video-fps 6 \
    --capture-training-root "$out" --allow-v171-on-policy-training-capture \
    --teacher-object-distance 1.0 --teacher-candidate-snap 1.0 \
    --mtu3d-python "$worker" --worker-script "$stage/scripts/mtu3d_objectnav_worker.py" \
    --mtu3d-root "$stage/third_party/MTU3D" \
    --stage1-checkpoint "$runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
    --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
    --stage2-checkpoint-profile ovon --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
    --adapter "$adapter" --adapter-report "$report" --v171-fast-aggregate-report "$aggregate" \
    --task-adapter "$task" --fastsam-checkpoint "$runtime/fastsam/checkpoints/FastSAM-x.pt" \
    --sonata-source "$runtime/ptv3/sonata" --fastsam-source-parent "$stage/third_party" \
    --zplusm-weights "$runtime/zplusm/checkpoints/model.safetensors" \
    --mvsplat-checkpoint "$runtime/mvsplat/checkpoints/re10k.ckpt" \
    --mvsplat-config "$runtime/mvsplat/configs/costvolume_re10k.yaml" \
    --hf-home "$runtime/physbench_envs/hf_home" --torch-home "$runtime/physbench_envs/torch_home" \
    >"$out/logs/shard${shard_index}.log" 2>&1
}

pids=()
for shard_index in $(seq 0 $((shard_count-1))); do
  gpu=$((4 + shard_index / 4))
  indices="$($driver - "$shard_index" "$episode_count" "$shard_count" <<'PY'
import sys
start,total,stride=map(int,sys.argv[1:])
print(','.join(map(str,range(start,total,stride))))
PY
)"
  run_one "$gpu" "$shard_index" "$indices" &
  pids+=("$!")
done

failed=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then failed=1; fi
done
test "$failed" -eq 0

mapfile -t records < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'records_*.jsonl' | sort)
mapfile -t labels < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'teacher_labels.jsonl' | sort)
test "${#records[@]}" -eq "$shard_count"
test "${#labels[@]}" -eq "$shard_count"
merge_args=(--selection "$selection" --expected-episode-count "$episode_count" \
  --expected-teacher-schema nav3r-objectnav-training-teacher/v86 --expected-task objectnav \
  --expected-rollout-policy frozen_v171_point_policy \
  --output "$out/teacher_labels_complete240.jsonl" --report "$out/teacher_merge_report.json")
audit_args=(--label "$out/teacher_labels_complete240.jsonl" --cache-root "$out/decision_caches" \
  --require-semantic-dim 768 --require-frozen-mtu3d-goal-dim 768 \
  --expected-rollout-policy frozen_v171_point_policy --output "$out/cache_audit.json")
for file in "${records[@]}"; do merge_args+=(--record "$file"); audit_args+=(--record "$file"); done
for file in "${labels[@]}"; do merge_args+=(--label "$file"); done
"$worker" "$stage/scripts/merge_online_teacher_labels_v30.py" "${merge_args[@]}"
"$worker" "$stage/scripts/audit_online_candidate_cache_v26.py" "${audit_args[@]}"

"$driver" - "$out" "$adapter" "$task" <<'PY'
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); adapter=pathlib.Path(sys.argv[2]); task=pathlib.Path(sys.argv[3])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
merge=json.load(open(root/'teacher_merge_report.json',encoding='utf-8'))
audit=json.load(open(root/'cache_audit.json',encoding='utf-8'))
records=[json.loads(x) for p in sorted(root.glob('shard*/records_*.jsonl')) for x in p.read_text().splitlines() if x]
assert len(records)==240 and all(r['status']=='complete' for r in records)
assert all(r['point_adapter_checkpoint_sha256']==sha(adapter) for r in records)
assert all(r['shared_task_adapter_checkpoint_sha256']==sha(task) for r in records)
assert merge['status']=='pass' and merge['complete_episode_count']==240
assert merge['rollout_policy']=='frozen_v171_point_policy'
assert audit['status']=='pass' and audit['rollout_policy']=='frozen_v171_point_policy'
result={
 'schema':'nav3r-objectnav-v172-v171-onpolicy-capture-report/v1','status':'passed',
 'episode_count':240,'teacher_decision_count':audit['decision_count'],'scene_count':audit['scene_count'],
 'target_point_evidence_rate':audit['target_point_evidence_rate'],
 'candidate_point_evidence_rate':audit['candidate_point_evidence_rate'],
 'semantic_candidate_coverage_rate':audit['semantic_candidate_coverage_rate'],
 'teacher_used_to_control_rollout':audit['teacher_used_to_control_rollout'],
 'goal_coordinates_in_cache_or_labels':audit['goal_coordinates_in_cache_or_labels'],
 'collector_point_adapter_sha256':sha(adapter),'collector_shared_task_adapter_sha256':sha(task),
}
assert result['teacher_used_to_control_rollout'] is False
assert result['goal_coordinates_in_cache_or_labels'] is False
(root/'collection_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
PY
printf 'ObjectNav v172 v171-on-policy official-train capture240: COMPLETE\n'
