#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TASK_DIR="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
SOURCE_DIR="$ROOT/runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
CAPTURE_DIR="$ROOT/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822"
LABEL="$CAPTURE_DIR/teacher_labels_complete600.jsonl"
QUALITY_PREFLIGHT="$CAPTURE_DIR/v178_quality_feature_preflight.json"
CONTROLLER="$ROOT/runtime/ptv3/objectnav_v178_early_quality_three_seed_controller_20260822"
GPU_SEED42="${OBJECTNAV_V178_GPU_SEED42:-5}"
GPU_SEED123="${OBJECTNAV_V178_GPU_SEED123:-6}"
GPU_SEED777="${OBJECTNAV_V178_GPU_SEED777:-7}"

for file in \
  "$LABEL" "$CAPTURE_DIR/collection_report.json" "$QUALITY_PREFLIGHT" \
  "$SOURCE_DIR/best_adapter_v172.pt" "$SOURCE_DIR/training_report.json" \
  "$TASK_DIR/best_objectnav_task_adapter.pt" "$TASK_DIR/training_report.json"; do
  test -s "$file"
done
jq -e '.status == "passed" and .efficacy_outcomes_used == false' "$QUALITY_PREFLIGHT" >/dev/null
test ! -e "$CONTROLLER"
mkdir -p "$CONTROLLER"

"$PYTHON" - "$CODE" "$LABEL" "$CAPTURE_DIR/collection_report.json" \
  "$SOURCE_DIR/best_adapter_v172.pt" "$SOURCE_DIR/training_report.json" \
  "$TASK_DIR/best_objectnav_task_adapter.pt" "$TASK_DIR/training_report.json" \
  "$QUALITY_PREFLIGHT" "$CONTROLLER/preregistration.json" \
  "$GPU_SEED42" "$GPU_SEED123" "$GPU_SEED777" <<'PY'
import hashlib,json,pathlib,sys
code,label,collection,source,source_report,task,task_report,quality_preflight,out=map(pathlib.Path,sys.argv[1:10])
gpus=list(map(int,sys.argv[10:13]))
assert len(gpus)==3 and len(set(gpus))==3 and all(4<=gpu<=7 for gpu in gpus)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
collection_payload=json.loads(collection.read_text(encoding='utf-8'))
assert collection_payload['status']=='passed'
assert collection_payload['episode_count']==600
assert collection_payload['rollout_policy']=='frozen_v175_bounded_source_policy'
payload={
 'schema':'nav3r-objectnav-v178-early-quality-preregistration/v1',
 'created_before_training_outcomes':True,
 'training_data':'official HM3D ObjectNav-v2 train, current frozen-v175 bounded-source on-policy states',
 'formal_hm3d_validation_touched':False,
 'frozen_source':{'adapter_sha256':sha(source),'report_sha256':sha(source_report)},
 'shared_task':{'adapter_sha256':sha(task),'report_sha256':sha(task_report)},
 'label_sha256':sha(label),'collection_report_sha256':sha(collection),
 'quality_feature_preflight_sha256':sha(quality_preflight),
 'seeds':[42,123,777],'steps':1500,'selection_interval':250,
 'gpu_assignment':dict(zip(['42','123','777'],gpus)),
 'scene_protocol':'same deterministic 116 train / 29 scene-disjoint selection split as bounded v172 source',
 'trainable':'v171 early-token bridge plus candidate-relative early quality gates; MTU3D/PTv3/v132 frozen',
 'quality_features':'candidate confidence/observations/freshness/shell coverage plus current reconstruction acceptance/depth error/trusted mass',
 'fusion_location':'candidate-owned PTv3 tokens before MTU3D spatial reasoning at zero-based layers 0,1,2',
 'checkpoint_selection':'correct-cloud train-only shared-baseline preservation/rescue objective; no controls or validation outcomes',
 'direction_gate':{
   'mean_online_action_gain_strictly_positive':True,
   'at_least_one_seed_positive':True,
   'at_least_two_of_three_seeds_nonnegative':True,
   'no_seed_below_baseline_by_more_than_half_pp':True,
   'aggregate_rescue_exceeds_harm':True,
   'ptv3_zero_exact_baseline_all_seeds':True,
   'frozen_integrity_all_seeds':True,
 },
 'controls_deferred_until_positive_online_direction':['coordinate_shuffle','wrong_scene'],
 'next_test':'paired real ObjectNav two-scene baseline/correct video smoke',
 'code_sha256':{
   p:sha(code/p) for p in [
     'scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
     'scripts/train_online_candidate_local_ptv3_mtu3d_v26.py',
     'scripts/aggregate_objectnav_v178_early_quality_three_seed.py',
     'scripts/audit_v177_v178_quality_feature_preflight.py',
     'nav3r/integration/mtu3d_ptv3_early_quality_gate_v178.py',
   ]
 },
}
out.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
PY

launch_one() {
  local seed="$1" gpu="$2"
  local out="$ROOT/runtime/ptv3/objectnav_v178_early_quality_seed${seed}_20260822"
  test ! -e "$out"
  mkdir -p "$out"
  (
    cd "$CODE"
    exec env CUDA_VISIBLE_DEVICES="$gpu" CUBLAS_WORKSPACE_CONFIG=:4096:8 \
      OMP_NUM_THREADS=8 PYTHONPATH="$CODE/third_party/MTU3D:$CODE" \
      MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1 \
      HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false \
      "$PYTHON" scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py \
        --project-root "$CODE" --mtu3d-root "$CODE/third_party/MTU3D" \
        --stage2-checkpoint "$ROOT/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
        --stage2-checkpoint-profile ovon \
        --sonata-checkpoint "$ROOT/runtime/ptv3/checkpoints/sonata.pth" \
        --fusion-mode objectnav_v178 \
        --shared-task-adapter "$TASK_DIR/best_objectnav_task_adapter.pt" \
        --shared-task-report "$TASK_DIR/training_report.json" \
        --allow-user-approved-shared-task-ground-shortfall \
        --initial-point-memory-adapter "$SOURCE_DIR/best_adapter_v172.pt" \
        --initial-point-memory-report "$SOURCE_DIR/training_report.json" \
        --label "$LABEL" --output-dir "$out" --seed "$seed" \
        --steps 1500 --selection-interval 250 \
        --selection-scene-count 29 --fold-count 1 --fold-index 0 \
        --maximum-decisions-per-scene 96 \
        --bridge-learning-rate 0.0001 --gate-learning-rate 0.0005 \
        --ranking-weight 0.5 --ranking-margin 0.20 \
        --point-aux-weight 0 --semantic-aux-weight 0 \
        --ground-loss-weight 1 --decision-loss-weight 0 \
        --harmful-override-weight 2.0 --rescue-weight 1.0 \
        --gate-sparsity-weight 0.01 --decision-wrong-abstention-weight 2.0 \
        --checkpoint-selection ground_preservation \
        --multi-positive-ground-loss listwise \
        --raw-gate-warmup-steps 0 \
        --v171-fast-baseline-correct-zero-only --device cuda:0
  ) >"$out/launcher.log" 2>&1 &
  local pid="$!"
  printf '%s\n' "$pid" >"$out/pid"
  printf '%s\t%s\t%s\t%s\n' "$seed" "$gpu" "$pid" "$out" \
    >>"$CONTROLLER/launched.tsv"
  pids+=("$pid")
}

pids=()
launch_one 42 "$GPU_SEED42"
launch_one 123 "$GPU_SEED123"
launch_one 777 "$GPU_SEED777"

failed=0
for pid in "${pids[@]}"; do if ! wait "$pid"; then failed=1; fi; done
test "$failed" -eq 0

"$PYTHON" "$CODE/scripts/aggregate_objectnav_v178_early_quality_three_seed.py" \
  --report "$ROOT/runtime/ptv3/objectnav_v178_early_quality_seed42_20260822/training_report.json" \
  --report "$ROOT/runtime/ptv3/objectnav_v178_early_quality_seed123_20260822/training_report.json" \
  --report "$ROOT/runtime/ptv3/objectnav_v178_early_quality_seed777_20260822/training_report.json" \
  --output "$CONTROLLER/aggregate.json"

printf 'ObjectNav v178 early-quality seed42/123/777 complete\n'
