#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TASK="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
CAPTURE="$ROOT/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822"
LABEL="$CAPTURE/teacher_labels_complete600.jsonl"
SEED="${OBJECTNAV_V182_SEED:?set OBJECTNAV_V182_SEED}"
GPU="${OBJECTNAV_V182_GPU:?set OBJECTNAV_V182_GPU}"
STEPS="${OBJECTNAV_V182_SOURCE_STEPS:-3000}"
OUTPUT="${OBJECTNAV_V182_OUTPUT:-$ROOT/runtime/ptv3/objectnav_v182_layer34_source_formal_seed${SEED}_20260823}"

test ! -e "$OUTPUT"
mkdir -p "$OUTPUT"
"$PYTHON" - "$OUTPUT/preregistration.json" "$CODE" "$LABEL" "$SEED" "$STEPS" <<'PY'
import hashlib,json,pathlib,sys
target,code,label=map(pathlib.Path,sys.argv[1:4]); seed=int(sys.argv[4]); steps=int(sys.argv[5])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
files=['scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
       'scripts/train_online_candidate_local_ptv3_mtu3d_v26.py',
       'scripts/launch_objectnav_v182_layer34_source_formal_h100.sh',
       'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py']
payload={
 'schema':'nav3r-objectnav-v182-layer34-source-formal-preregistration/v1',
 'created_before_training_results':True,
 'data':{'split':'official_hm3d_train_only','rollout_policy':'frozen_v175_bounded_source_policy',
         'teacher_after_action':True,'train_selection_scenes':[116,29],
         'maximum_decisions_per_scene':96,'formal_validation_touched':False,
         'label_sha256':sha(label)},
 'architecture':{'phase':'A_candidate_local_source','frozen':['ZPlusM','PTv3','MTU3D','v132','v182_quality_gate'],
   'trainable':['point_projection','same_source_semantic_key','relative_geometry','shell_attention','rank8_output_lora'],
   'candidate_points_max':64,'shells_m':[[0,.5],[.5,1.5],[1.5,3]],
   'insertion':'once_after_mtu3d_layer3_before_layer4','post_logit_residual':False},
 'optimization':{'seed':seed,'steps':steps,'selection_interval':250,
   'ground_weight':1.0,'decision_weight':1.0,'ranking_weight':.5,
   'baseline_preservation_weight':1.0,'controls_used':False,
   'selection':'online_action_rescue_minus_harm_then_accuracy'},
 'phase_b_and_controls_deferred':True,
 'code_sha256':{name:sha(code/name) for name in files}}
target.write_text(json.dumps(payload,ensure_ascii=False,indent=2)+'\n')
PY

export PYTHONPATH="$CODE:$CODE/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1 MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES="$GPU" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=8
set +e
"$PYTHON" "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$CODE" --mtu3d-root "$CODE/third_party/MTU3D" \
  --stage2-checkpoint "$ROOT/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$ROOT/runtime/ptv3/checkpoints/sonata.pth" \
  --fusion-mode objectnav_v182_source \
  --shared-task-adapter "$TASK/best_objectnav_task_adapter.pt" \
  --shared-task-report "$TASK/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$LABEL" --output-dir "$OUTPUT" \
  --seed "$SEED" --steps "$STEPS" --selection-interval 250 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0001 --gate-learning-rate 0.0005 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 1 \
  --harmful-override-weight 1 \
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 0 --defer-external-causal-evaluation \
  --device cuda:0 >"$OUTPUT/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi
jq -e '
 .schema == "nav3r-mtu3d-ptv3-layer34-candidate-source-training/v182" and
 .status == "phase1_ready" and .best_step > 0 and
 .v182_onpolicy_label_acceptance.passed == true and
 .v182_dynamic_layer34_source_audit.passed == true and
 .frozen_integrity.mtu3d_state_unchanged == true and
 .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true and
 .frozen_integrity.v182_quality_gate_frozen_unchanged_or_absent == true and
 .frozen_integrity.trainable_bridge_state_changed == true and
 .nonzero_bridge_gradient_steps > 0
' "$OUTPUT/training_report.json" >/dev/null
printf 'v182 phase-A formal seed %s: COMPLETE\n' "$SEED"
