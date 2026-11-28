#!/usr/bin/env bash
# E2 (bare_frame program): on-policy training-state capture driven by the BARE frozen MTU3D policy
# (no v132 task residual, no point adapter, no v183) with shadow ZPlusM reconstruction + frozen PTv3
# candidate-local memory saved per decision, using the byte-bound deployment settings of the paper runs
# (500 steps, 12-turn scan, defer_commit_until_translation, reset_before_rotation_after_rejection).
#
# Derived from staging/v170_early_ptv3_token_srt_20260821/scripts/run_objectnav_v177_bounded_source_capture_600_h100.sh.
# Differences: --policy mtu3d_baseline; no --adapter-report/--task-adapter/--allow-v177-*; the --adapter path is
# required by the runner CLI but never loaded for mtu3d_baseline (records assert point_adapter_kind is null);
# --zplusm-navigation-update-schedule defer_commit_until_translation; expected rollout policy frozen_mtu3d_baseline.
#
# Environment knobs (all optional):
#   BARE_CAPTURE_OUT            output root (must not exist)
#   BARE_CAPTURE_SELECTION      selection json (default: the official-train 600-episode / 145-scene manifest)
#   BARE_CAPTURE_EPISODE_COUNT  episodes to run from the selection (default 600; smoke: 2)
#   BARE_CAPTURE_GPUS           space-separated physical GPU ids (default "6 7")
#   BARE_CAPTURE_PROCS_PER_GPU  concurrent shards per GPU (default 5)
#   BARE_CAPTURE_MODE           formal | smoke (smoke writes smoke_report.json instead of collection_report.json)
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
runtime="$root/runtime"
stage="$runtime/staging/bare_frame_20260918/code"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
selection="${BARE_CAPTURE_SELECTION:-$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/train_selection30.json}"
out="${BARE_CAPTURE_OUT:?set BARE_CAPTURE_OUT}"
mode="${BARE_CAPTURE_MODE:-formal}"
episode_count="${BARE_CAPTURE_EPISODE_COUNT:-600}"
read -r -a gpus <<<"${BARE_CAPTURE_GPUS:-6 7}"
procs_per_gpu="${BARE_CAPTURE_PROCS_PER_GPU:-5}"
shard_count=$(( ${#gpus[@]} * procs_per_gpu ))
if (( shard_count > episode_count )); then shard_count="$episode_count"; fi
scene_root="$runtime/objectnav_hm3d_v2/data/scene_datasets/hm3d"
# Required by the runner/worker CLI for either policy; never loaded when --policy mtu3d_baseline.
unused_adapter="$runtime/ptv3/objectnav_v182_layer34_gate_formal_r2_seed123_20260823/best_adapter_v182.pt"
expected_policy=frozen_mtu3d_baseline

test ! -e "$out"
test "$mode" = formal -o "$mode" = smoke
for file in "$selection" "$unused_adapter" \
  "$stage/scripts/run_mtu3d_objectnav_ab.py" "$stage/scripts/mtu3d_objectnav_worker.py" \
  "$stage/scripts/merge_online_teacher_labels_v30.py" "$stage/scripts/audit_online_candidate_cache_v26.py" \
  "$stage/scripts/audit_v178_quality_fields_contract.py" \
  "$stage/scripts/audit_v177_v178_quality_feature_preflight.py"; do test -s "$file"; done
for gpu in "${gpus[@]}"; do [[ "$gpu" =~ ^[4-7]$ ]] || { printf 'GPU %s not allowed (only 4-7)\n' "$gpu" >&2; exit 2; }; done
mkdir -p "$out/decision_caches" "$out/logs"

# Materialize the exact episode list used (first $episode_count rows of the source manifest) so the runner,
# the merger and the preregistration all refer to one file; for the formal 600-episode run it equals the source.
source_selection="$selection"
selection="$out/selection_used.json"
"$driver" - "$source_selection" "$selection" "$episode_count" <<'PY'
import collections,hashlib,json,pathlib,sys
source,target,n=pathlib.Path(sys.argv[1]),pathlib.Path(sys.argv[2]),int(sys.argv[3])
payload=json.loads(source.read_text(encoding="utf-8")); rows=list(payload["episodes"][:n])
assert len(rows)==n
result={k:v for k,v in payload.items() if k not in {"episodes","selection_sha256","episode_count","unique_scene_count","category_counts"}}
result.update({"schema":"nav3r-hm3d-objectnav-selection/bare-capture-subset","role":"official_train_bare_onpolicy_capture",
 "episode_count":n,"unique_scene_count":len({r["scene_id"] for r in rows}),
 "category_counts":dict(collections.Counter(r["object_category"] for r in rows)),"episodes":rows,
 "source_selection_path":str(source),"source_selection_sha256":hashlib.sha256(source.read_bytes()).hexdigest()})
canonical=json.dumps(result,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode()
result["selection_sha256"]=hashlib.sha256(canonical).hexdigest()
target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
print(json.dumps({"selection_used":str(target),"episode_count":n,"scene_count":result["unique_scene_count"]}))
PY

"$driver" - "$out/preregistration.json" "$selection" "$stage" "$unused_adapter" "$episode_count" "$mode" "${gpus[*]}" "$procs_per_gpu" "$shard_count" <<'PY'
import hashlib,json,pathlib,sys,collections
target,selection,stage,adapter=map(pathlib.Path,sys.argv[1:5]);episode_count=int(sys.argv[5]);mode=sys.argv[6]
gpus=[int(g) for g in sys.argv[7].split()];procs=int(sys.argv[8]);shards=int(sys.argv[9])
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
payload=json.loads(selection.read_text(encoding='utf-8'));rows=payload['episodes']
assert len(rows)>=episode_count
used=rows[:episode_count]
files=['scripts/mtu3d_objectnav_worker.py','scripts/run_mtu3d_objectnav_ab.py',
 'scripts/merge_online_teacher_labels_v30.py','scripts/audit_online_candidate_cache_v26.py',
 'scripts/audit_v178_quality_fields_contract.py','scripts/audit_v177_v178_quality_feature_preflight.py',
 'nav3r/integration/sonata_bridge.py','nav3r/integration/mtu3d_ptv3_candidate_memory.py',
 'scripts/run_objectnav_bare_onpolicy_capture_h100.sh']
pre={'schema':'nav3r-objectnav-bare-onpolicy-capture-preregistration/v1','program':'bare_frame_program_20260918','experiment_id':'E2',
 'mode':mode,'created_before_collection_outcomes':True,
 'purpose':'collect official-HM3D-train on-policy decision states under the deployed BARE frozen MTU3D policy (the new paper baseline) with shadow ZPlusM reconstruction + frozen PTv3 candidate-local memory, for retraining the candidate-local reader in the bare reference frame',
 'split':'official HM3D ObjectNav-v2 train only','episode_count':episode_count,
 'scene_count':len({str(r['scene_id']) for r in used}),
 'category_counts':dict(collections.Counter(str(r['object_category']) for r in used)),
 'rollout_policy':'frozen_mtu3d_baseline','v132_anywhere':False,'point_adapter_loaded':False,'v183':False,
 'zplusm_navigation_update_schedule':'defer_commit_until_translation',
 'zplusm_rejection_state_policy':'reset_before_rotation_after_rejection',
 'teacher_timing':'computed after deployed decision and never used to control rollout',
 'teacher':{'object_distance_m':1.0,'candidate_snap_m':1.0,'schema':'nav3r-objectnav-training-teacher/v86'},
 'goal_coordinates_available_to_policy_cache_or_label':False,
 'reconstruction_quality_snapshot_required_per_decision':True,
 'v178_quality_fields_required':['local_confidence','local_observation_count','local_age'],
 'parallelism':{'gpu_indices':gpus,'processes_per_gpu':procs,'shard_count':shards},
 'formal_hm3d_validation_touched':False,'selection_sha256':sha(selection),'selection_path':str(selection),'source_selection_path':payload.get('source_selection_path'),'source_selection_sha256':payload.get('source_selection_sha256'),
 'unused_adapter_cli_path':str(adapter),'unused_adapter_sha256':sha(adapter),
 'code_root':str(stage),'code_sha256':{name:sha(stage/name) for name in files}}
target.write_text(json.dumps(pre,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps({k:pre[k] for k in ('episode_count','scene_count','category_counts','parallelism')}))
PY

"$driver" - "$selection" "$scene_root" "$episode_count" <<'PY'
import json,pathlib,sys
rows=json.loads(pathlib.Path(sys.argv[1]).read_text())['episodes'][:int(sys.argv[3])]; root=pathlib.Path(sys.argv[2])
for scene in sorted({str(row['scene_id']) for row in rows}):
 assert len(list(root.rglob(f'{scene}.basis.glb')))==1, scene
 assert len(list(root.rglob(f'{scene}.basis.navmesh')))==1, scene
print(json.dumps({'asset_preflight':'passed','scene_count':len({str(r['scene_id']) for r in rows})}))
PY

run_one() {
  local gpu="$1" shard_index="$2" indices="$3"
  local shard="$out/shard${shard_index}"
  mkdir -p "$shard"
  CUDA_VISIBLE_DEVICES="$gpu" PYTHONPATH="$stage:$root/code" MAGNUM_LOG=quiet HABITAT_SIM_LOG=quiet \
  HF_HOME="$runtime/physbench_envs/hf_home" TRANSFORMERS_CACHE="$runtime/physbench_envs/hf_home/hub" \
  TORCH_HOME="$runtime/physbench_envs/torch_home" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4 \
  "$driver" "$stage/scripts/run_mtu3d_objectnav_ab.py" \
    --root "$stage" --dataset-root "$runtime/objectnav_hm3d_v2/data/datasets/objectnav_hm3d_v2" \
    --scene-root "$scene_root" --split train --selection "$selection" --episode-count "$episode_count" \
    --maximum-episodes-per-scene 100 --selection-seed 20260821 --selection-candidates-per-category 0 \
    --gpu-index 0 --maximum-navmesh-snap-m inf --maximum-navmesh-horizontal-snap-m 0.0001 \
    --navmesh-alignment-audit-m 0.0001 --maximum-initial-scan-displacement-m 0.0001 \
    --output-root "$shard" --policy mtu3d_baseline --indices "$indices" \
    --candidate-local-control-mode none --sensor-width 360 --sensor-height 640 --hfov-deg 42 \
    --max-steps 500 --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
    --zplusm-reconstruction-window 2 --zplusm-rejection-state-policy reset_before_rotation_after_rejection \
    --zplusm-navigation-update-schedule defer_commit_until_translation \
    --decision-interval 0 --observation-window 8 --success-distance 0.10 \
    --move-forward-step 0.25 --minimum-forward-displacement 0.05 \
    --navigation-turn-degrees 30 --turn-threshold-deg 16 --video-fps 6 \
    --capture-training-root "$out" \
    --teacher-object-distance 1.0 --teacher-candidate-snap 1.0 \
    --mtu3d-python "$worker" --worker-script "$stage/scripts/mtu3d_objectnav_worker.py" \
    --mtu3d-root "$stage/third_party/MTU3D" \
    --stage1-checkpoint "$runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
    --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
    --stage2-checkpoint-profile ovon --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
    --adapter "$unused_adapter" \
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
  gpu="${gpus[$(( shard_index / procs_per_gpu ))]}"
  indices="$($driver - "$shard_index" "$episode_count" "$shard_count" <<'PY'
import sys
start,total,stride=map(int,sys.argv[1:]); print(','.join(map(str,range(start,total,stride))))
PY
)"
  run_one "$gpu" "$shard_index" "$indices" & pids+=("$!")
  printf 'shard=%s gpu=%s indices=%s pid=%s\n' "$shard_index" "$gpu" "$indices" "$!"
done
printf '%s\n' "${pids[@]}" >"$out/shard_pids.txt"
failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
printf 'shards_failed=%s\n' "$failed" >"$out/shards_exit.txt"
test "$failed" -eq 0

mapfile -t records < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'records_*.jsonl' | sort)
mapfile -t labels < <(find "$out" -mindepth 2 -maxdepth 3 -type f -name 'teacher_labels.jsonl' | sort)
test "${#records[@]}" -eq "$shard_count"
test "${#labels[@]}" -eq "$shard_count"
merged="$out/teacher_labels_complete${episode_count}.jsonl"
merge_args=(--selection "$selection" --expected-episode-count "$episode_count" \
  --expected-teacher-schema nav3r-objectnav-training-teacher/v86 --expected-task objectnav \
  --expected-rollout-policy "$expected_policy" \
  --output "$merged" --report "$out/teacher_merge_report.json")
audit_args=(--label "$merged" --cache-root "$out/decision_caches" \
  --require-semantic-dim 768 --require-frozen-mtu3d-goal-dim 768 \
  --expected-rollout-policy "$expected_policy" --output "$out/cache_audit.json")
for file in "${records[@]}"; do merge_args+=(--record "$file"); audit_args+=(--record "$file"); done
for file in "${labels[@]}"; do merge_args+=(--label "$file"); done
"$worker" "$stage/scripts/merge_online_teacher_labels_v30.py" "${merge_args[@]}"
"$worker" "$stage/scripts/audit_online_candidate_cache_v26.py" "${audit_args[@]}"
"$worker" "$stage/scripts/audit_v178_quality_fields_contract.py"   --label "$merged" --output "$out/v178_quality_fields_contract.json" || true
"$worker" "$stage/scripts/audit_v177_v178_quality_feature_preflight.py"   --label "$merged" --maximum-records "$episode_count"   --output "$out/v178_quality_feature_preflight.json" || true
# Both audits were written for point-policy collectors and require a collector point-adapter SHA
# ("single_frozen_collector_source"). The bare collector has none BY DESIGN, so that single check is
# waived here and every other field-level check must pass (sample-size checks are waived only in smoke mode).
"$driver" - "$out" "$mode" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]);mode=sys.argv[2]
waived={'single_frozen_collector_source'}
if mode=='smoke': waived|={'sample_has_at_least_100_decisions','reconstruction_quality_has_at_least_five_unique_states'}
report={}
for name in ('v178_quality_fields_contract.json','v178_quality_feature_preflight.json'):
    d=json.loads((root/name).read_text()); checks=d['checks']
    failed=[k for k,v in checks.items() if not v and k not in waived]
    assert d['efficacy_outcomes_used'] is False and d.get('formal_hm3d_validation_touched',False) is False
    assert not failed, (name,failed)
    report[name]={'checks':checks,'waived':sorted(waived&set(checks)),'passed_after_waiver':True}
report['bare_collector_note']='collector_point_adapter_sha256 is null because the rollout policy is the bare frozen MTU3D (no point adapter); no v132.'
(root/'quality_audit_bare_waiver.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v['waived'] for k,v in report.items() if isinstance(v,dict)}))
PY

"$driver" - "$out" "$episode_count" "$mode" "$expected_policy" <<'PY'
import json,pathlib,sys
root=pathlib.Path(sys.argv[1]);n=int(sys.argv[2]);mode=sys.argv[3];policy=sys.argv[4]
merge=json.loads((root/'teacher_merge_report.json').read_text()); audit=json.loads((root/'cache_audit.json').read_text())
quality=json.loads((root/'v178_quality_fields_contract.json').read_text())
preflight=json.loads((root/'v178_quality_feature_preflight.json').read_text())
waiver=json.loads((root/'quality_audit_bare_waiver.json').read_text())
records=[json.loads(x) for p in sorted(root.glob('shard*/records_*.jsonl')) for x in p.read_text().splitlines() if x]
assert len(records)==n and all(r['status']=='complete' for r in records)
assert all(r['policy']=='mtu3d_baseline' and r['shared_task_adapter'] is None and r['point_adapter_kind'] is None for r in records)
assert all(r['zplusm_navigation_update_schedule']=='defer_commit_until_translation' for r in records)
assert merge['status']=='pass' and merge['complete_episode_count']==n and merge['rollout_policy']==policy
assert audit['status']=='pass' and audit['rollout_policy']==policy
assert quality['efficacy_outcomes_used'] is False and preflight['efficacy_outcomes_used'] is False
assert all(v.get('passed_after_waiver') for k,v in waiver.items() if isinstance(v,dict))
qualities=[record['reconstruction_quality'] for record in audit['records']]
assert qualities and all(q['schema']=='nav3r-zplusm-reconstruction-quality-snapshot/v1' for q in qualities)
result={'schema':'nav3r-objectnav-bare-onpolicy-capture-report/v1','status':'passed','mode':mode,
 'episode_count':n,'teacher_decision_count':audit['decision_count'],'scene_count':audit['scene_count'],
 'target_point_evidence_rate':audit['target_point_evidence_rate'],
 'candidate_point_evidence_rate':audit['candidate_point_evidence_rate'],
 'semantic_candidate_coverage_rate':audit['semantic_candidate_coverage_rate'],
 'v178_quality_fields_contract_status':quality['status'],'v178_quality_fields_checks':quality['checks'],'quality_audit_waiver':waiver,'v178_quality_field_ranges':quality['ranges'],
 'v178_quality_feature_preflight_status':preflight['status'],'v178_quality_feature_preflight_checks':preflight['checks'],
 'v178_quality_candidate_relative_variation_rate':preflight['candidate_relative_variation_rate'],
 'mean_decision_time_reconstruction_acceptance_rate':sum(q['acceptance_rate'] for q in qualities)/len(qualities),
 'teacher_used_to_control_rollout':audit['teacher_used_to_control_rollout'],
 'goal_coordinates_in_cache_or_labels':audit['goal_coordinates_in_cache_or_labels'],
 'rollout_policy':policy,'v132_anywhere':False,'point_adapter_loaded':False,
 'stop_sr_025_descriptive':sum(1 for r in records if r['stop_called'] and float(r['final_dtg_m'])<=0.25)/n,
 'mean_runtime_seconds':sum(float(r['runtime_seconds']) for r in records)/n}
assert result['teacher_used_to_control_rollout'] is False and result['goal_coordinates_in_cache_or_labels'] is False
name='smoke_report.json' if mode=='smoke' else 'collection_report.json'
(root/name).write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result,ensure_ascii=False,indent=2))
PY
printf 'ObjectNav bare on-policy capture (%s, %s episodes): COMPLETE\n' "$mode" "$episode_count"
