#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
stage="$root/runtime/staging/v170_early_ptv3_token_srt_20260821"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
selection="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json"
smoke="$runtime/objectnav_hm3d_v2/v177_bounded_source_capture_smoke_r2_20260822/smoke_report.json"
source="$runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
adapter="$source/best_adapter_v172.pt"
report="$source/training_report.json"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818/best_objectnav_task_adapter.pt"
out="${OBJECTNAV_V177_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_capture_train600_r1_20260822}"
scene_root="$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d"
episode_count=600
shard_count=24

test ! -e "$out"
for file in "$selection" "$smoke" "$adapter" "$report" "$task" \
  "$stage/scripts/audit_v178_quality_fields_contract.py" \
  "$stage/scripts/audit_v177_v178_quality_feature_preflight.py"; do test -s "$file"; done
jq -e '.status == "passed" and .rollout_policy == "frozen_v175_bounded_source_policy" and .teacher_used_to_control_rollout == false and .goal_coordinates_in_cache_or_labels == false' "$smoke" >/dev/null
test "$(jq '.episodes|length' "$selection")" -eq "$episode_count"
test "$(jq '[.episodes[].scene_id]|unique|length' "$selection")" -eq 145
mkdir -p "$out/decision_caches" "$out/logs"

"$driver" - "$out/preregistration.json" "$selection" "$smoke" "$stage" "$adapter" "$report" "$task" <<'PY'
import hashlib,json,pathlib,sys
target,selection,smoke,stage,adapter,report,task=map(pathlib.Path,sys.argv[1:])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
rows=json.loads(selection.read_text(encoding='utf-8'))['episodes']
assert len(rows)==600 and len({str(r['scene_id']) for r in rows})==145
categories={name:sum(str(r['object_category'])==name for r in rows) for name in sorted({str(r['object_category']) for r in rows})}
assert categories=={'bed':100,'chair':100,'plant':100,'sofa':100,'toilet':100,'tv_monitor':100}
files=['scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
 'scripts/merge_online_teacher_labels_v30.py','scripts/audit_online_candidate_cache_v26.py',
 'scripts/audit_v178_quality_fields_contract.py',
 'scripts/audit_v177_v178_quality_feature_preflight.py',
 'nav3r/integration/sonata_bridge.py',
 'scripts/run_objectnav_v177_bounded_source_capture_600_h100.sh']
payload={'schema':'nav3r-objectnav-v177-bounded-source-quality-fields-capture600-preregistration/v2',
 'created_before_collection_outcomes':True,
 'purpose':'collect current bounded-source official-HM3D-train on-policy states for early-token quality-gated repair',
 'split':'official HM3D ObjectNav-v2 train only','episode_count':600,'scene_count':145,
 'category_counts':categories,'rollout_policy':'frozen_v175_bounded_source_policy',
 'teacher_timing':'computed after deployed decision and never used to control rollout',
 'v178_quality_fields_required':['local_confidence','local_observation_count','local_age'],
 'observation_count_semantics':'at_most_one_increment_per_accepted_update_per_voxel',
 'age_semantics':'accepted_update_steps_since_voxel_last_observed',
 'goal_coordinates_available_to_policy_cache_or_label':False,
 'reconstruction_quality_snapshot_required_per_decision':True,
 'parallelism':{'gpu_indices':[4,5,6,7],'processes_per_gpu':6,'shard_count':24},
 'formal_hm3d_validation_touched':False,'selection_sha256':sha(selection),
 'smoke_report_sha256':sha(smoke),'source_adapter_sha256':sha(adapter),
 'source_report_sha256':sha(report),'task_adapter_sha256':sha(task),
 'code_sha256':{name:sha(stage/name) for name in files}}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
PY

"$driver" - "$selection" "$scene_root" <<'PY'
import json,pathlib,sys
rows=json.loads(pathlib.Path(sys.argv[1]).read_text())['episodes']; root=pathlib.Path(sys.argv[2])
for scene in sorted({str(row['scene_id']) for row in rows}):
 assert len(list(root.rglob(f'{scene}.basis.glb')))==1
 assert len(list(root.rglob(f'{scene}.basis.navmesh')))==1
print(json.dumps({'asset_preflight':'passed','scene_count':145}))
PY

run_one() {
  local gpu="$1" shard_index="$2" indices="$3"
  local shard="$out/shard${shard_index}"
  mkdir -p "$shard"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$stage:$root/code" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet \
  HF_HOME="$runtime/physbench_envs/hf_home" TRANSFORMERS_CACHE="$runtime/physbench_envs/hf_home/hub" \
  TORCH_HOME="$runtime/physbench_envs/torch_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false "$driver" "$stage/scripts/run_mtu3d_objectnav_ab.py" \
    --root "$stage" --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --scene-root "$scene_root" --split train --selection "$selection" --episode-count "$episode_count" \
    --maximum-episodes-per-scene 100 --selection-seed 20260821 --selection-candidates-per-category 0 \
    --gpu-index 0 --maximum-navmesh-snap-m inf --maximum-navmesh-horizontal-snap-m 0.0001 \
    --navmesh-alignment-audit-m 0.0001 --maximum-initial-scan-displacement-m 0.0001 \
    --output-root "$shard" --policy nav3r_zplusm_mtu3d --indices "$indices" \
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
    >"$out/logs/shard${shard_index}.log" 2>&1
}

pids=()
for shard_index in $(seq 0 $((shard_count-1))); do
  gpu=$((4 + shard_index / 6))
  indices="$($driver - "$shard_index" "$episode_count" "$shard_count" <<'PY'
import sys
start,total,stride=map(int,sys.argv[1:]); print(','.join(map(str,range(start,total,stride))))
PY
)"
  run_one "$gpu" "$shard_index" "$indices" & pids+=("$!")
done
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

mapfile -t records < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'records_*.jsonl' | sort)
mapfile -t labels < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'teacher_labels.jsonl' | sort)
test "${#records[@]}" -eq "$shard_count"
test "${#labels[@]}" -eq "$shard_count"
merge_args=(--selection "$selection" --expected-episode-count "$episode_count" \
  --expected-teacher-schema nav3r-objectnav-training-teacher/v86 --expected-task objectnav \
  --expected-rollout-policy frozen_v175_bounded_source_policy \
  --output "$out/teacher_labels_complete600.jsonl" --report "$out/teacher_merge_report.json")
audit_args=(--label "$out/teacher_labels_complete600.jsonl" --cache-root "$out/decision_caches" \
  --require-semantic-dim 768 --require-frozen-mtu3d-goal-dim 768 \
  --expected-rollout-policy frozen_v175_bounded_source_policy --output "$out/cache_audit.json")
for file in "${records[@]}"; do merge_args+=(--record "$file"); audit_args+=(--record "$file"); done
for file in "${labels[@]}"; do merge_args+=(--label "$file"); done
"$worker" "$stage/scripts/merge_online_teacher_labels_v30.py" "${merge_args[@]}"
"$worker" "$stage/scripts/audit_online_candidate_cache_v26.py" "${audit_args[@]}"
"$worker" "$stage/scripts/audit_v178_quality_fields_contract.py" \
  --label "$out/teacher_labels_complete600.jsonl" \
  --output "$out/v178_quality_fields_contract.json"
jq -e '.status == "passed" and .efficacy_outcomes_used == false and .formal_hm3d_validation_touched == false' \
  "$out/v178_quality_fields_contract.json" >/dev/null
"$worker" "$stage/scripts/audit_v177_v178_quality_feature_preflight.py" \
  --label "$out/teacher_labels_complete600.jsonl" --maximum-records 600 \
  --output "$out/v178_quality_feature_preflight.json"
jq -e '.status == "passed" and .efficacy_outcomes_used == false and .formal_hm3d_validation_touched == false' \
  "$out/v178_quality_feature_preflight.json" >/dev/null

"$driver" - "$out" "$adapter" "$task" <<'PY'
import hashlib,json,pathlib,sys
root=pathlib.Path(sys.argv[1]); adapter=pathlib.Path(sys.argv[2]); task=pathlib.Path(sys.argv[3])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
merge=json.loads((root/'teacher_merge_report.json').read_text()); audit=json.loads((root/'cache_audit.json').read_text())
quality=json.loads((root/'v178_quality_fields_contract.json').read_text())
preflight=json.loads((root/'v178_quality_feature_preflight.json').read_text())
records=[json.loads(x) for p in sorted(root.glob('shard*/records_*.jsonl')) for x in p.read_text().splitlines() if x]
assert len(records)==600 and all(r['status']=='complete' for r in records)
assert all(r['point_adapter_checkpoint_sha256']==sha(adapter) for r in records)
assert all(r['shared_task_adapter_checkpoint_sha256']==sha(task) for r in records)
assert merge['status']=='pass' and merge['complete_episode_count']==600
assert merge['rollout_policy']=='frozen_v175_bounded_source_policy'
assert audit['status']=='pass' and audit['rollout_policy']=='frozen_v175_bounded_source_policy'
assert quality['status']=='passed' and quality['efficacy_outcomes_used'] is False
assert preflight['status']=='passed' and preflight['efficacy_outcomes_used'] is False
qualities=[record['reconstruction_quality'] for record in audit['records']]
assert qualities and all(q['schema']=='nav3r-zplusm-reconstruction-quality-snapshot/v1' for q in qualities)
result={'schema':'nav3r-objectnav-v177-bounded-source-onpolicy-capture-report/v1','status':'passed',
 'episode_count':600,'teacher_decision_count':audit['decision_count'],'scene_count':audit['scene_count'],
 'target_point_evidence_rate':audit['target_point_evidence_rate'],
 'candidate_point_evidence_rate':audit['candidate_point_evidence_rate'],
 'semantic_candidate_coverage_rate':audit['semantic_candidate_coverage_rate'],
 'v178_quality_fields_contract_status':quality['status'],
 'v178_quality_field_ranges':quality['ranges'],
 'v178_quality_feature_preflight_status':preflight['status'],
 'v178_quality_candidate_relative_variation_rate':preflight['candidate_relative_variation_rate'],
 'mean_decision_time_reconstruction_acceptance_rate':sum(q['acceptance_rate'] for q in qualities)/len(qualities),
 'teacher_used_to_control_rollout':audit['teacher_used_to_control_rollout'],
 'goal_coordinates_in_cache_or_labels':audit['goal_coordinates_in_cache_or_labels'],
 'rollout_policy':'frozen_v175_bounded_source_policy',
 'collector_point_adapter_sha256':sha(adapter),'collector_shared_task_adapter_sha256':sha(task)}
assert result['teacher_used_to_control_rollout'] is False and result['goal_coordinates_in_cache_or_labels'] is False
(root/'collection_report.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
PY
printf 'ObjectNav v177 bounded-source official-train capture600: COMPLETE\n'
