#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TASK="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
CAPTURE="$ROOT/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822"
LABEL="$CAPTURE/teacher_labels_complete600.jsonl"
SOURCE="${OBJECTNAV_V182_SOURCE:-$ROOT/runtime/ptv3/objectnav_v182_layer34_source_smoke_r1_seed777_20260823}"
OUTPUT="${OBJECTNAV_V182_OUTPUT:-$ROOT/runtime/ptv3/objectnav_v182_layer34_gate_smoke_r1_seed777_20260823}"
GPU="${OBJECTNAV_V182_GPU:-6}"

test ! -e "$OUTPUT"
for path in \
  "$CAPTURE/collection_report.json" "$LABEL" \
  "$TASK/best_objectnav_task_adapter.pt" "$TASK/training_report.json" \
  "$SOURCE/best_source_v182.pt" "$SOURCE/training_report.json" \
  "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  "$CODE/scripts/train_online_candidate_local_ptv3_mtu3d_v26.py" \
  "$CODE/scripts/launch_objectnav_v182_layer34_gate_smoke_h100.sh" \
  "$CODE/nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py"; do
  test -s "$path"
done
mkdir -p "$OUTPUT"

"$PYTHON" - "$OUTPUT/preregistration.json" "$CODE" "$LABEL" \
  "$SOURCE/best_source_v182.pt" "$SOURCE/training_report.json" <<'PY'
import hashlib,json,pathlib,sys
target,code,label,source,source_report=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
files=[
 'scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
 'scripts/train_online_candidate_local_ptv3_mtu3d_v26.py',
 'scripts/launch_objectnav_v182_layer34_gate_smoke_h100.sh',
 'nav3r/integration/mtu3d_ptv3_layer34_quality_gate_v182.py']
payload={
 'schema':'nav3r-objectnav-v182-layer34-gate-smoke-preregistration/v1',
 'created_before_training_results':True,
 'role':'phase_b_architecture_gradient_freeze_and_zero_exact_smoke_only',
 'not_efficacy_evidence':True,
 'data':{'split':'official_hm3d_train_only','formal_validation_touched':False,
         'label_sha256':sha(label)},
 'frozen_source':{'adapter_sha256':sha(source),'report_sha256':sha(source_report)},
 'architecture':{
  'source':'frozen_phase_a_candidate_local_layer3_to_layer4_source',
  'trainable':'candidate_query_source_delta_and_reconstruction_quality_gate_only',
  'formula':'tanh(candidate_score)*Q_recon*has_local_ptv3',
  'zero_initialized':True,'post_logit_residual':False},
 'loss':{'ground':1.0,'decision':1.0,'baseline_preservation':1.0,
         'source_rescue':1.0,'gate_sparsity':0.01,'controls_used':False},
 'smoke':{'steps':2,'seed':777,'final_optimizer_state_for_audit':True},
 'future_formal_training_not_authorized_by_this_smoke':True,
 'code_sha256':{name:sha(code/name) for name in files},
}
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
  --fusion-mode objectnav_v182_gate \
  --shared-task-adapter "$TASK/best_objectnav_task_adapter.pt" \
  --shared-task-report "$TASK/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --initial-point-memory-adapter "$SOURCE/best_source_v182.pt" \
  --initial-point-memory-report "$SOURCE/training_report.json" \
  --label "$LABEL" --output-dir "$OUTPUT" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0001 --gate-learning-rate 0.0005 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 1 \
  --harmful-override-weight 1 --rescue-weight 1 --gate-sparsity-weight 0.01 \
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 0 --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation --v171-fast-baseline-correct-zero-only \
  --device cuda:0 >"$OUTPUT/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi

jq -e '
 .schema == "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182" and
 .formal_hm3d_validation_touched == false and .optimizer_steps == 2 and
 .v182_onpolicy_label_acceptance.passed == true and
 .v182_frozen_source_load.complete == true and
 .v182_dynamic_layer34_source_audit.passed == true and
 .v182_dynamic_layer34_source_audit.single_insertion_after_layer3_before_layer4 == true and
 .v182_dynamic_layer34_source_audit.frozen_source_raw_query_delta_nonzero == true and
 .v182_dynamic_layer34_source_audit.trained_public_gate_nonzero == true and
 .v182_dynamic_layer34_source_audit.ptv3_zero_public_ground_exact_cached_baseline == true and
 .v182_dynamic_layer34_source_audit.ptv3_zero_public_decision_exact_cached_baseline == true and
 .frozen_integrity.mtu3d_state_unchanged == true and
 .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true and
 .frozen_integrity.v182_phase_a_source_frozen_unchanged_or_absent == true and
 .frozen_integrity.trainable_bridge_state_changed == true and
 .nonzero_bridge_gradient_steps > 0
' "$OUTPUT/training_report.json" >/dev/null

printf 'ObjectNav v182 layer3->4 quality-gate architecture smoke: COMPLETE\n'
