#!/usr/bin/env bash
set -euo pipefail

# Two-step architecture/gradient smoke. No efficacy claim and no HM3D
# development/formal-validation episode is touched.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V166_CODE:-$root/runtime/staging/v166_joint_action_fusion_20260819}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
source="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed777_fold0_20260819"
output="${OBJECTNAV_V166_OUTPUT:-$runtime/ptv3/objectnav_v166_joint_action_smoke_seed777_fold0_20260819}"
gpu="${OBJECTNAV_V166_GPU:-6}"

for file in \
  "$labels" \
  "$source/v140/best_point_ranker.pt" \
  "$source/v140/training_report.json" \
  "$source/v132/best_objectnav_task_adapter.pt" \
  "$source/v132/training_report.json" \
  "$code/scripts/train_mtu3d_ptv3_joint_action_fusion_v166.py"; do
  test -s "$file"
done
test ! -e "$output/training_report.json"
mkdir -p "$output"

export PYTHONPATH="$code:$code/third_party/MTU3D"
export MTU3D_QUERY_ONLY=1
export MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES="$gpu"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

set +e
"$python" "$code/scripts/train_mtu3d_ptv3_joint_action_fusion_v166.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$source/v140/best_point_ranker.pt" \
  --point-ranker-report "$source/v140/training_report.json" \
  --fusion-mode objectnav_v166 \
  --shared-task-adapter "$source/v132/best_objectnav_task_adapter.pt" \
  --shared-task-report "$source/v132/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$labels" --output-dir "$output" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 5 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0002 --gate-learning-rate 0.0005 \
  --ranking-weight 0.25 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 1 \
  --causal-hard-negative-weight 0.5 \
  --control-abstention-weight 0.05 \
  --harmful-override-weight 1.0 --rescue-weight 1.0 \
  --gate-sparsity-weight 0.005 --decision-wrong-abstention-weight 0 \
  --causal-hard-negative-margin 0.05 \
  --checkpoint-selection ground_preservation \
  --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 1 \
  --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation \
  --device cuda:0
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi

jq -e '
  .schema == "nav3r-mtu3d-ptv3-joint-action-cross-attention-training/v166"
  and .formal_hm3d_validation_touched == false
  and .optimizer_steps == 2
  and .frozen_integrity.mtu3d_state_unchanged == true
  and .frozen_integrity.point_ranker_state_matches_declared_policy == true
  and .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true
  and .frozen_integrity.trainable_bridge_state_changed == true
  and .frozen_integrity.nonzero_bridge_gradient_steps_positive == true
  and .architecture_smoke_use_final_state == true
  and .v166_dynamic_score_audit.passed == true
  and .v166_dynamic_score_audit.correct_ground_delta_nonzero == true
  and .v166_dynamic_score_audit.correct_decision_delta_nonzero == true
  and .v166_dynamic_score_audit.correct_cross_attention_active == true
  and .v166_dynamic_score_audit.coordinate_changes_v140_source_logits == true
  and .v166_dynamic_score_audit.coordinate_changes_fused_ground_logits == true
  and .v166_dynamic_score_audit.coordinate_changes_fused_decision_logits == true
  and .v166_dynamic_score_audit.ptv3_zero_ground_logits_exact_cached_baseline == true
  and .v166_dynamic_score_audit.ptv3_zero_decision_logits_exact_cached_baseline == true
  and .v166_online_aligned_training_filter.task_row_share == 1
  and .v166_online_aligned_training_filter.decision_wrong_rows > 0
  and .trainable_report.architecture_audit.v140_type_logits_used_for_deployment == true
  and .trainable_report.architecture_audit.mtu3d_candidate_query_features_used == true
  and .trainable_report.architecture_audit.candidate_local_ptv3_tokens_cross_attended == true
  and .final_causal_evaluation == null
' "$output/training_report.json" >/dev/null

printf 'ObjectNav v166 joint-action architecture smoke: PASS\n'
