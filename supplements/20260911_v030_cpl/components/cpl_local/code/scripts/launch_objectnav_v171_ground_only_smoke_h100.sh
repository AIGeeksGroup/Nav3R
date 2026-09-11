#!/usr/bin/env bash
set -euo pipefail

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="${OBJECTNAV_V171_CODE:-$ROOT/runtime/staging/v170_early_ptv3_token_srt_20260821}"
PYTHON="$ROOT/runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
TASK_DIR="$ROOT/runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
LABEL="$ROOT/runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
OUTPUT="${OBJECTNAV_V171_OUTPUT:-$ROOT/runtime/ptv3/objectnav_v171_early_token_ground_smoke_r1_seed777_20260821}"
GPU="${OBJECTNAV_V171_GPU:-7}"

for file in \
  "$LABEL" \
  "$TASK_DIR/best_objectnav_task_adapter.pt" \
  "$TASK_DIR/training_report.json" \
  "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  "$CODE/nav3r/integration/mtu3d_ptv3_early_token_srt_v170.py" \
  "$CODE/nav3r/integration/mtu3d_ptv3_early_token_ground_v171.py"; do
  test -s "$file"
done
test ! -e "$OUTPUT/training_report.json"
mkdir -p "$OUTPUT"

export PYTHONPATH="$CODE:$CODE/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1
export MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES="$GPU"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export OMP_NUM_THREADS=6

set +e
"$PYTHON" "$CODE/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$CODE" \
  --mtu3d-root "$CODE/third_party/MTU3D" \
  --stage2-checkpoint "$ROOT/runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$ROOT/runtime/ptv3/checkpoints/sonata.pth" \
  --fusion-mode objectnav_v171 \
  --shared-task-adapter "$TASK_DIR/best_objectnav_task_adapter.pt" \
  --shared-task-report "$TASK_DIR/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$LABEL" \
  --output-dir "$OUTPUT" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0002 --gate-learning-rate 0.001 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 0 \
  --harmful-override-weight 2.0 \
  --checkpoint-selection ground_preservation \
  --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 1 \
  --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation \
  --v171-fast-baseline-correct-zero-only \
  --device cuda:0 >"$OUTPUT/run.log" 2>&1
RC=$?
set -e
if [[ "$RC" -ne 0 && "$RC" -ne 3 ]]; then exit "$RC"; fi

jq -e '
  .schema == "nav3r-mtu3d-ptv3-early-token-ground-training/v171"
  and .formal_hm3d_validation_touched == false
  and .optimizer_steps == 2
  and .frozen_integrity.mtu3d_state_unchanged == true
  and .frozen_integrity.point_ranker_state_unchanged_or_absent == true
  and .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true
  and .frozen_integrity.trainable_bridge_state_changed == true
  and .frozen_integrity.nonzero_bridge_gradient_steps_positive == true
  and .architecture_smoke_use_final_state == true
  and .v171_dynamic_early_token_audit.passed == true
  and .v171_dynamic_early_token_audit.correct_raw_query_delta_nonzero == true
  and .v171_dynamic_early_token_audit.correct_decision_logits_exact_cached_baseline_or_not_applicable == true
  and .v171_dynamic_early_token_audit.ptv3_zero_query_delta_exact_zero == true
  and .v171_dynamic_early_token_audit.ptv3_zero_ground_logits_exact_cached_baseline == true
  and .v171_dynamic_early_token_audit.ptv3_zero_decision_logits_exact_cached_baseline == true
  and .v171_online_aligned_training_filter.task_rows_after > 0
  and .v171_online_aligned_training_filter.decision_wrong_rows_role == "excluded_because_exact_frozen_decision_cannot_rescue_action"
  and .v171_train_only_objective.decision_logits_trainable_or_modified == false
  and .v171_train_only_objective.coordinate_or_wrong_controls_used_for_training == false
  and .final_causal_evaluation == null
' "$OUTPUT/training_report.json" >/dev/null

printf 'ObjectNav v171 early-token ground-only architecture smoke: PASS\n'
