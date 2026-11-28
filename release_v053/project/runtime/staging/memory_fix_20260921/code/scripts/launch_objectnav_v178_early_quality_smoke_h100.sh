#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TASK="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
SOURCE="$ROOT/runtime/ptv3/objectnav_v172_onpolicy_trust_smoke_r6_source_panel_seed777_20260821"
CAPTURE="$ROOT/runtime/objectnav_hm3d_v2/v177_bounded_source_onpolicy_quality_fields_train600_r2_20260822"
LABEL="$CAPTURE/teacher_labels_complete600.jsonl"
QUALITY_PREFLIGHT="$CAPTURE/v178_quality_feature_preflight.json"
OUTPUT="${OBJECTNAV_V178_OUTPUT:-$ROOT/runtime/ptv3/objectnav_v178_early_quality_smoke_r4_seed777_20260822}"
GPU="${OBJECTNAV_V178_GPU:-6}"

test ! -e "$OUTPUT"
for path in \
  "$CAPTURE/collection_report.json" "$LABEL" \
  "$SOURCE/best_adapter_v172.pt" "$SOURCE/training_report.json" \
  "$TASK/best_objectnav_task_adapter.pt" "$TASK/training_report.json" \
  "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  "$CODE/scripts/train_online_candidate_local_ptv3_mtu3d_v26.py" \
  "$CODE/scripts/audit_v177_v178_quality_feature_preflight.py" \
  "$CODE/nav3r/integration/mtu3d_ptv3_early_quality_gate_v178.py"; do
  test -s "$path"
done
mkdir -p "$OUTPUT"

"$PYTHON" "$CODE/scripts/audit_v177_v178_quality_feature_preflight.py" \
  --label "$LABEL" --maximum-records 600 --output "$QUALITY_PREFLIGHT" \
  >"$OUTPUT/quality_preflight.stdout.json"
jq -e '.status == "passed" and .efficacy_outcomes_used == false and .formal_hm3d_validation_touched == false' "$QUALITY_PREFLIGHT" >/dev/null

"$PYTHON" - "$OUTPUT/preregistration.json" "$CODE" "$LABEL" \
  "$SOURCE/best_adapter_v172.pt" "$CAPTURE/collection_report.json" \
  "$QUALITY_PREFLIGHT" <<'PY'
import hashlib,json,pathlib,sys
target,code,label,source,collection,quality_preflight=map(pathlib.Path,sys.argv[1:])
def sha(path):
 h=hashlib.sha256()
 with path.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''): h.update(block)
 return h.hexdigest()
files=[
 'scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py',
 'scripts/train_online_candidate_local_ptv3_mtu3d_v26.py',
 'scripts/audit_v177_v178_quality_feature_preflight.py',
 'scripts/launch_objectnav_v178_early_quality_smoke_h100.sh',
 'nav3r/integration/mtu3d_ptv3_early_quality_gate_v178.py']
payload={
 'schema':'nav3r-objectnav-v178-early-quality-smoke-preregistration/v1',
 'created_before_training_results':True,
 'role':'architecture_gradient_and_causal_data_contract_smoke_only',
 'not_efficacy_evidence':True,
 'data':{
  'split':'official_hm3d_train_only',
  'rollout_policy':'frozen_v175_bounded_source_policy',
  'scene_split':'immutable_source_116_train_29_selection',
  'formal_validation_touched':False,
  'label_sha256':sha(label),'collection_report_sha256':sha(collection),
  'quality_feature_preflight_sha256':sha(quality_preflight)},
 'architecture':{
  'initial_source':'embedded_v171_candidate_tokens_from_exact_v172_collector',
  'insertion':'candidate_owned_ptv3_tokens_before_spatial_reasoning_in_mtu3d_layers_0_1_2',
  'quality_gate':'candidate_local_absolute_plus_within_step_relative_plus_reconstruction_quality',
  'closed_candidate':'bit_exact_frozen_mtu3d_baseline',
  'post_logit_residual':False,'decision_logits_modified':False},
 'smoke':{'steps':2,'seed':777,'final_optimizer_state_for_audit':True},
 'future_formal_training_not_authorized_by_this_smoke':True,
 'source_adapter_sha256':sha(source),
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
  --fusion-mode objectnav_v178 \
  --shared-task-adapter "$TASK/best_objectnav_task_adapter.pt" \
  --shared-task-report "$TASK/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --initial-point-memory-adapter "$SOURCE/best_adapter_v172.pt" \
  --initial-point-memory-report "$SOURCE/training_report.json" \
  --label "$LABEL" --output-dir "$OUTPUT" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0001 --gate-learning-rate 0.0005 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 0 \
  --harmful-override-weight 2 --rescue-weight 1 \
  --gate-sparsity-weight 0.01 --decision-wrong-abstention-weight 2 \
  --checkpoint-selection ground_preservation --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 0 --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation --v171-fast-baseline-correct-zero-only \
  --device cuda:0 >"$OUTPUT/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi

jq -e '
 .schema == "nav3r-mtu3d-ptv3-early-quality-gate-training/v178" and
 .formal_hm3d_validation_touched == false and .optimizer_steps == 2 and
 .v178_onpolicy_label_acceptance.passed == true and
 .v178_cached_baseline_contract.shared_task_reproduction_exact == true and
 .v178_dynamic_early_quality_audit.passed == true and
 .v178_dynamic_early_quality_audit.online_reconstruction_quality_snapshot_consumed == true and
 .v178_dynamic_early_quality_audit.all_three_quality_gates_audited == true and
 .v178_dynamic_early_quality_audit.correct_raw_bypasses_only_quality_gate_all_layers == true and
 .v178_dynamic_early_quality_audit.correct_quality_probabilities_finite_and_bounded == true and
 .v178_dynamic_early_quality_audit.ptv3_zero_quality_gates_closed_all_layers == true and
 .frozen_integrity.mtu3d_state_unchanged == true and
 .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true and
 .frozen_integrity.trainable_bridge_state_changed == true and
 .nonzero_bridge_gradient_steps > 0 and
 .v161_decision_wrong_abstention_steps == 2 and
 .trainable_report.architecture_audit.candidate_level_hard_abstention == true and
 .trainable_report.architecture_audit.post_logit_residual_used == false
' "$OUTPUT/training_report.json" >/dev/null

printf 'ObjectNav v178 early-quality architecture smoke: COMPLETE\n'
