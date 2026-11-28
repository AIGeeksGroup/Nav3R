#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
source_selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
source="$runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
adapter="$source/best_adapter_v172.pt"
report="$source/training_report.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V177_SMOKE_ROOT:-$runtime/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r2_20260822}"
prior="$runtime/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r1_20260821"
selection="$out/train_selection2.json"
scene_root="$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d"
gpu0="${OBJECTNAV_V177_SMOKE_GPU0:-6}"
gpu1="${OBJECTNAV_V177_SMOKE_GPU1:-7}"

test ! -e "$out"
for file in "$source_selection" "$adapter" "$report" "$task" "$prior/preregistration.json" \
  "$stage/scripts/audit_v178_quality_fields_contract.py"; do test -s "$file"; done
test "$(find "$prior" -mindepth 2 -maxdepth 3 -type f -name 'records_*.jsonl' -exec cat {} + | wc -l)" -eq 2
mkdir -p "$out/decision_caches" "$out/logs"
"$driver" - "$source_selection" "$selection" "$out/preregistration.json" "$stage" "$adapter" "$report" "$task" <<'PY'
import collections,hashlib,json,pathlib,sys
source,selection,prereg,stage,adapter,report,task=map(pathlib.Path,sys.argv[1:])
payload=json.loads(source.read_text(encoding='utf-8')); rows=list(payload['episodes'][:2])
result={k:v for k,v in payload.items() if k not in {'episodes','selection_sha256','episode_count','unique_scene_count','category_counts'}}
result.update({'schema':'nav3r-hm3d-objectnav-selection/v177-bounded-capture-smoke',
 'role':'official_train_v175_bounded_source_capture_architecture_smoke_only',
 'episode_count':2,'unique_scene_count':len({r['scene_id'] for r in rows}),
 'category_counts':dict(collections.Counter(r['object_category'] for r in rows)),'episodes':rows})
canonical=json.dumps(result,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()
result['selection_sha256']=hashlib.sha256(canonical).hexdigest()
selection.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
files=['scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
 'scripts/smoke_objectnav_v177_bounded_source_capture_h100.sh',
 'scripts/audit_v178_quality_fields_contract.py','nav3r/integration/sonata_bridge.py']
pre={'schema':'nav3r-objectnav-v177-bounded-source-capture-smoke-preregistration/v1',
 'created_before_collection_outcomes':True,'split':'official HM3D ObjectNav-v2 train only',
 'episode_count':2,'rollout_policy':'frozen_v175_bounded_source_policy',
 'teacher_timing':'after deployed decision; never controls rollout',
 'v178_quality_fields_required':['local_confidence','local_observation_count','local_age'],
 'formal_hm3d_validation_touched':False,'source_adapter_sha256':sha(adapter),
 'prior_smoke_failure':{'root':'v177_bounded_source_capture_smoke_r1_20260821',
  'completed_trajectory_count':2,
  'failure_class':'post_rollout_merger_missing_new_policy_enum',
  'model_data_policy_or_threshold_changed':False,
  'r2_adds_reconstruction_quality_snapshot_to_each_cache':True},
 'source_report_sha256':sha(report),'task_adapter_sha256':sha(task),
 'selection_sha256':sha(selection),'code_sha256':{name:sha(stage/name) for name in files}}
prereg.write_text(json.dumps(pre,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
PY

run_one() {
  local gpu="$1" index="$2"
  local shard="$out/shard${index}"
  mkdir -p "$shard"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$stage:$root/code" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet \
  HF_HOME="$runtime/physbench_envs/hf_home" TRANSFORMERS_CACHE="$runtime/physbench_envs/hf_home/hub" \
  TORCH_HOME="$runtime/physbench_envs/torch_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false "$driver" "$stage/scripts/run_mtu3d_objectnav_ab.py" \
    --root "$stage" --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --scene-root "$scene_root" --split train --selection "$selection" --episode-count 2 \
    --maximum-episodes-per-scene 100 --selection-seed 20260821 --selection-candidates-per-category 0 \
    --gpu-index 0 --maximum-navmesh-snap-m inf --maximum-navmesh-horizontal-snap-m 0.0001 \
    --navmesh-alignment-audit-m 0.0001 --maximum-initial-scan-displacement-m 0.0001 \
    --output-root "$shard" --policy nav3r_zplusm_mtu3d --indices "$index" \
    --candidate-local-control-mode none --sensor-width 360 --sensor-height 640 --hfov-deg 42 \
    --max-steps 500 --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
    --zplusm-reconstruction-window 2 --zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --decision-interval 0 --observation-window 8 --success-distance 0.10 \
    --move-forward-step 0.25 --minimum-forward-displacement 0.05 \
    --navigation-turn-degrees 30 --turn-threshold-deg 16 --video-fps 6 \
    --capture-training-root "$out" --allow-v177-bounded-source-training-capture \
    --teacher-object-distance 1.0 --teacher-candidate-snap 1.0 \
    --mtu3d-python "$worker" --worker-script "$stage/scripts/mtu3d_objectnav_worker.py" \
    --mtu3d-root "$stage/third_party/MTU3D" \
    --stage1-checkpoint "$runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
    --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
    --stage2-checkpoint-profile ovon --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
    --adapter "$adapter" --adapter-report "$report" --task-adapter "$task" \
    --fastsam-checkpoint "$runtime/fastsam/checkpoints/FastSAM-x.pt" \
    --sonata-source "$runtime/ptv3/sonata" --fastsam-source-parent "$stage/third_party" \
    --zplusm-weights "$runtime/zplusm/checkpoints/model.safetensors" \
    --mvsplat-checkpoint "$runtime/mvsplat/checkpoints/re10k.ckpt" \
    --mvsplat-config "$runtime/mvsplat/configs/costvolume_re10k.yaml" \
    --hf-home "$runtime/physbench_envs/hf_home" --torch-home "$runtime/physbench_envs/torch_home" \
    >"$out/logs/shard${index}.log" 2>&1
}

run_one "$gpu0" 0 & p0=$!
run_one "$gpu1" 1 & p1=$!
failed=0
for pid in "$p0" "$p1"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0
mapfile -t records < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'records_*.jsonl' | sort)
mapfile -t labels < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'teacher_labels.jsonl' | sort)
test "${#records[@]}" -eq 2
test "${#labels[@]}" -eq 2
merge_args=(--selection "$selection" --expected-episode-count 2 \
  --expected-teacher-schema nav3r-objectnav-training-teacher/v86 --expected-task objectnav \
  --expected-rollout-policy frozen_v175_bounded_source_policy \
  --output "$out/teacher_labels_complete2.jsonl" --report "$out/teacher_merge_report.json")
audit_args=(--label "$out/teacher_labels_complete2.jsonl" --cache-root "$out/decision_caches" \
  --require-semantic-dim 768 --require-frozen-mtu3d-goal-dim 768 \
  --expected-rollout-policy frozen_v175_bounded_source_policy --output "$out/cache_audit.json")
for file in "${records[@]}"; do merge_args+=(--record "$file"); audit_args+=(--record "$file"); done
for file in "${labels[@]}"; do merge_args+=(--label "$file"); done
"$worker" "$stage/scripts/merge_online_teacher_labels_v30.py" "${merge_args[@]}"
"$worker" "$stage/scripts/audit_online_candidate_cache_v26.py" "${audit_args[@]}"
"$worker" "$stage/scripts/audit_v178_quality_fields_contract.py" \
  --label "$out/teacher_labels_complete2.jsonl" \
  --output "$out/v178_quality_fields_contract.json"
jq -e '.status == "passed" and .efficacy_outcomes_used == false and .formal_hm3d_validation_touched == false' \
  "$out/v178_quality_fields_contract.json" >/dev/null
"$driver" - "$out" "$adapter" "$task" <<'PY'
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); adapter=pathlib.Path(sys.argv[2]); task=pathlib.Path(sys.argv[3])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
merge=json.loads((root/'teacher_merge_report.json').read_text()); audit=json.loads((root/'cache_audit.json').read_text())
quality=json.loads((root/'v178_quality_fields_contract.json').read_text())
records=[json.loads(x) for p in sorted(root.glob('shard*/records_*.jsonl')) for x in p.read_text().splitlines() if x]
assert len(records)==2 and all(r['status']=='complete' for r in records)
assert all(r['point_adapter_checkpoint_sha256']==sha(adapter) for r in records)
assert all(r['shared_task_adapter_checkpoint_sha256']==sha(task) for r in records)
assert merge['status']=='pass' and merge['rollout_policy']=='frozen_v175_bounded_source_policy'
assert audit['status']=='pass' and audit['rollout_policy']=='frozen_v175_bounded_source_policy'
assert quality['status']=='passed' and quality['efficacy_outcomes_used'] is False
assert audit['decision_count']>0 and audit['scene_count']==2
result={'schema':'nav3r-objectnav-v177-bounded-source-capture-smoke/v1','status':'passed',
 'episode_count':2,'teacher_decision_count':audit['decision_count'],'scene_count':audit['scene_count'],
 'target_point_evidence_rate':audit['target_point_evidence_rate'],
 'candidate_point_evidence_rate':audit['candidate_point_evidence_rate'],
 'v178_quality_fields_contract_status':quality['status'],
 'v178_quality_field_ranges':quality['ranges'],
 'teacher_used_to_control_rollout':False,'goal_coordinates_in_cache_or_labels':False,
 'rollout_policy':'frozen_v175_bounded_source_policy',
 'collector_point_adapter_sha256':sha(adapter),'collector_shared_task_adapter_sha256':sha(task)}
(root/'smoke_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
PY
printf 'ObjectNav v177 bounded-source capture smoke: PASS\n'
