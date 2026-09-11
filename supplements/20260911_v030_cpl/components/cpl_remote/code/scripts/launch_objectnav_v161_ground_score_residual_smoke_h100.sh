#!/usr/bin/env bash
set -euo pipefail

# Two-step architecture/gradient smoke only.  No efficacy claim is made and
# no HM3D development/formal validation episode is touched.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V161_CODE:-$root/runtime/staging/v161_ground_score_residual_20260819}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker="$runtime/ptv3/objectnav_v140_geometric_shell_accum8_seed777_20260818"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="${OBJECTNAV_V161_OUTPUT:-$runtime/ptv3/objectnav_v161_ground_score_residual_smoke_seed777_20260819}"
gpu="${OBJECTNAV_V161_GPU:-6}"

for file in \
  "$labels" \
  "$ranker/best_point_ranker.pt" \
  "$ranker/training_report.json" \
  "$task/best_objectnav_task_adapter.pt" \
  "$task/training_report.json" \
  "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py"; do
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
"$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$ranker/best_point_ranker.pt" \
  --point-ranker-report "$ranker/training_report.json" \
  --fusion-mode objectnav_v161 \
  --shared-task-adapter "$task/best_objectnav_task_adapter.pt" \
  --shared-task-report "$task/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$labels" \
  --output-dir "$output" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0002 --gate-learning-rate 0.001 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 0 \
  --causal-hard-negative-weight 0.5 \
  --control-abstention-weight 0.1 \
  --harmful-override-weight 1.0 \
  --rescue-weight 1.0 \
  --gate-sparsity-weight 0.01 \
  --decision-wrong-abstention-weight 1.0 \
  --causal-hard-negative-margin 0.05 \
  --checkpoint-selection ground_preservation \
  --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 1 \
  --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation \
  --device cuda:0
trainer_rc=$?
set -e

if [[ "$trainer_rc" -ne 0 && "$trainer_rc" -ne 3 ]]; then
  exit "$trainer_rc"
fi

jq -e '
  .schema == "nav3r-mtu3d-ptv3-v140-ground-score-residual-training/v161"
  and .formal_hm3d_validation_touched == false
  and .controls_used_for_training == true
  and .controls_used_for_checkpoint_selection == false
  and .optimizer_steps == 2
  and .frozen_integrity.mtu3d_state_unchanged == true
  and .frozen_integrity.point_ranker_state_unchanged_or_absent == true
  and .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true
  and .frozen_integrity.trainable_bridge_state_changed == true
  and .frozen_integrity.nonzero_bridge_gradient_steps_positive == true
  and .architecture_smoke_use_final_state == true
  and .v161_dynamic_score_audit.passed == true
  and .v161_dynamic_score_audit.correct_ground_delta_nonzero == true
  and .v161_dynamic_score_audit.coordinate_changes_v140_source_logits == true
  and .v161_dynamic_score_audit.coordinate_changes_fused_ground_logits == true
  and .v161_dynamic_score_audit.ptv3_zero_ground_logits_exact_cached_baseline == true
  and .v161_dynamic_score_audit.decision_logits_exact_cached_baseline_all_three == true
  and .v161_online_aligned_training_filter.teacher_label_used_at_deployment == false
  and .v161_online_aligned_training_filter.task_rows_after > 0
  and .v161_online_aligned_training_filter.decision_wrong_abstention_rows > 0
  and .v161_decision_wrong_abstention_steps == 2
  and .trainable_report.architecture_audit.v140_final_ground_logits_used == true
  and .trainable_report.architecture_audit.v140_geometry_score_residual_used == true
  and .trainable_report.architecture_audit.mtu3d_decision_logits_modified == false
  and .trainable_report.architecture_audit.inactive_candidate_class_modified == false
  and .final_causal_evaluation == null
' "$output/training_report.json" >/dev/null

printf 'ObjectNav v161 frozen-v140 explicit Ground-score residual smoke: PASS\n'
