#!/usr/bin/env bash
set -euo pipefail

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817"
label="$capture/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker_root="${OBJECTNAV_V103_RANKER_ROOT:-$runtime/ptv3/objectnav_v102_hierarchical_multipositive_dev_seed42_20260817}"
output="${OBJECTNAV_V103_OUTPUT:-$runtime/ptv3/objectnav_v103_hierarchical_logit_fusion_dev_seed42_20260817}"
gpu="${OBJECTNAV_V103_GPU:-7}"
seed="${OBJECTNAV_V103_SEED:-42}"
steps="${OBJECTNAV_V103_STEPS:-1500}"
interval="${OBJECTNAV_V103_SELECTION_INTERVAL:-100}"
gradient_accumulation_rows="${OBJECTNAV_V103_GRADIENT_ACCUMULATION_ROWS:-1}"
allow_type_shortfall="${OBJECTNAV_V103_ALLOW_TYPE_THRESHOLD_ONLY_DEVELOPMENT:-0}"
fusion_variant="${OBJECTNAV_V103_FUSION_VARIANT:-v103_scalar}"
ground_only="${OBJECTNAV_V103_GROUND_ONLY:-0}"
joint_aligned_ground_loss="${OBJECTNAV_V103_JOINT_ALIGNED_GROUND_LOSS:-0}"
joint_aligned_ground_aux_weight="${OBJECTNAV_V103_JOINT_ALIGNED_GROUND_AUX_WEIGHT:-0.25}"
shared_task_root="${OBJECTNAV_V103_SHARED_TASK_ROOT:-}"
stage2_checkpoint="${OBJECTNAV_V103_STAGE2_CHECKPOINT:-$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin}"
positive_set_objective="${OBJECTNAV_V103_POSITIVE_SET_OBJECTIVE:-peak}"
learning_rate="${OBJECTNAV_V103_LEARNING_RATE:-1e-2}"
allow_shared_task_ground_shortfall="${OBJECTNAV_V103_ALLOW_USER_APPROVED_SHARED_GROUND_SHORTFALL:-0}"
allow_coordinate_specificity_shortfall="${OBJECTNAV_V103_ALLOW_USER_APPROVED_COORDINATE_SPECIFICITY_SHORTFALL:-0}"
point_control_binding_audit="${OBJECTNAV_V103_POINT_CONTROL_BINDING_AUDIT:-}"
evaluation_only_gate_checkpoint="${OBJECTNAV_V103_EVALUATION_ONLY_GATE_CHECKPOINT:-}"

for file in \
  "$label" \
  "$ranker_root/best_point_ranker.pt" \
  "$ranker_root/training_report.json"; do
  test -s "$file"
done
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code"

extra_args=()
if [[ -n "$shared_task_root" ]]; then
  for file in \
    "$stage2_checkpoint" \
    "$shared_task_root/best_objectnav_task_adapter.pt" \
    "$shared_task_root/training_report.json" \
    "$shared_task_root/shared_task_logits.pt"; do
    test -s "$file"
  done
  extra_args+=(
    --mtu3d-stage2-checkpoint "$stage2_checkpoint"
    --shared-task-adapter "$shared_task_root/best_objectnav_task_adapter.pt"
    --shared-task-report "$shared_task_root/training_report.json"
    --shared-task-logit-cache "$shared_task_root/shared_task_logits.pt"
  )
fi
if [[ "$allow_type_shortfall" == "1" ]]; then
  extra_args+=(--allow-v102-type-threshold-only-development)
fi
if [[ "$allow_shared_task_ground_shortfall" == "1" ]]; then
  extra_args+=(--allow-user-approved-shared-task-ground-shortfall)
fi
if [[ "$allow_coordinate_specificity_shortfall" == "1" ]]; then
  test -s "$point_control_binding_audit"
  extra_args+=(
    --allow-user-approved-coordinate-specificity-shortfall
    --point-control-binding-audit "$point_control_binding_audit"
  )
fi
if [[ -n "$evaluation_only_gate_checkpoint" ]]; then
  test -s "$evaluation_only_gate_checkpoint"
  extra_args+=(--evaluation-only-gate-checkpoint "$evaluation_only_gate_checkpoint")
fi
if [[ "$ground_only" == "1" ]]; then
  extra_args+=(--ground-only-fusion)
fi
if [[ "$joint_aligned_ground_loss" == "1" ]]; then
  extra_args+=(
    --joint-aligned-ground-loss
    --joint-aligned-ground-aux-weight "$joint_aligned_ground_aux_weight"
  )
fi

exec "$python" "$code/scripts/train_mtu3d_ptv3_hierarchical_logit_fusion_v103.py" \
  --project-root "$code" \
  --label "$label" \
  --point-ranker-checkpoint "$ranker_root/best_point_ranker.pt" \
  --point-ranker-report "$ranker_root/training_report.json" \
  --output-dir "$output" \
  --seed "$seed" \
  --selection-scene-count 29 \
  --fold-count 1 \
  --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --steps "$steps" \
  --selection-interval "$interval" \
  --gradient-accumulation-rows "$gradient_accumulation_rows" \
  --learning-rate "$learning_rate" \
  --ground-loss-weight 1.0 \
  --decision-loss-weight 1.0 \
  --positive-set-objective "$positive_set_objective" \
  --fusion-variant "$fusion_variant" \
  "${extra_args[@]}" \
  --device cuda:0
