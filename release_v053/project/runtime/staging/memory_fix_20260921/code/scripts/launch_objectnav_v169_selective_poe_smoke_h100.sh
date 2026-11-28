#!/usr/bin/env bash
set -euo pipefail

# Two-step architecture/gradient smoke only.  It uses official HM3D train
# caches and does not touch development or formal validation episodes.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V169_CODE:-$root/runtime/staging/v169_selective_poe_20260820}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
source="$runtime/ptv3/objectnav_v161_online_action_aligned_e2e_oof_seed777_fold0_20260819"
output="${OBJECTNAV_V169_OUTPUT:-$runtime/ptv3/objectnav_v169_selective_poe_smoke_seed777_fold0_20260820}"
gpu="${OBJECTNAV_V169_GPU:-6}"

for file in \
  "$labels" \
  "$source/v140/best_point_ranker.pt" \
  "$source/v140/training_report.json" \
  "$source/v132/best_objectnav_task_adapter.pt" \
  "$source/v132/training_report.json" \
  "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  "$code/nav3r/integration/mtu3d_ptv3_selective_poe_v169.py"; do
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
export OMP_NUM_THREADS=4

set +e
"$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$source/v140/best_point_ranker.pt" \
  --point-ranker-report "$source/v140/training_report.json" \
  --fusion-mode objectnav_v169 \
  --shared-task-adapter "$source/v132/best_objectnav_task_adapter.pt" \
  --shared-task-report "$source/v132/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$labels" --output-dir "$output" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 5 --fold-index 0 \
  --maximum-decisions-per-scene 96 \
  --bridge-learning-rate 0.0002 --gate-learning-rate 0.001 \
  --ranking-weight 0.25 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 0 \
  --causal-hard-negative-weight 0.5 \
  --control-abstention-weight 0.1 \
  --harmful-override-weight 1.0 \
  --rescue-weight 1.0 \
  --gate-sparsity-weight 0.01 \
  --decision-wrong-abstention-weight 1.0 \
  --expert-loss-weight 1.0 \
  --advantage-gate-weight 1.0 \
  --causal-hard-negative-margin 0.05 \
  --checkpoint-selection ground_preservation \
  --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 0 \
  --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation \
  --device cuda:0 >"$output/run.log" 2>&1
rc=$?
set -e
if [[ "$rc" -ne 0 && "$rc" -ne 3 ]]; then exit "$rc"; fi

jq -e '
  .schema == "nav3r-mtu3d-ptv3-selective-candidate-poe-training/v169"
  and .formal_hm3d_validation_touched == false
  and .optimizer_steps == 2
  and .frozen_integrity.mtu3d_state_unchanged == true
  and .frozen_integrity.point_ranker_state_unchanged_or_absent == true
  and .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true
  and .frozen_integrity.trainable_bridge_state_changed == true
  and .frozen_integrity.nonzero_bridge_gradient_steps_positive == true
  and .architecture_smoke_use_final_state == true
  and .v169_dynamic_selective_audit.passed == true
  and .v169_dynamic_selective_audit.raw_correct_ground_delta_nonzero == true
  and .v169_dynamic_selective_audit.coordinate_changes_v140_source_logits == true
  and .v169_dynamic_selective_audit.coordinate_changes_raw_candidate_evidence == true
  and .v169_dynamic_selective_audit.ptv3_zero_ground_logits_exact_cached_baseline == true
  and .v169_dynamic_selective_audit.ptv3_zero_hard_gate_inactive == true
  and .v169_dynamic_selective_audit.inactive_candidate_class_delta_exact_zero == true
  and .v169_dynamic_selective_audit.decision_logits_exact_cached_baseline_all_conditions == true
  and .v161_online_aligned_training_filter.teacher_label_used_at_deployment == false
  and .v161_online_aligned_training_filter.task_rows_after > 0
  and .v161_online_aligned_training_filter.decision_wrong_abstention_rows > 0
  and .v161_decision_wrong_abstention_steps == 2
  and .trainable_report.architecture_audit.candidate_scope == "frozen_mtu3d_selected_class_only"
  and .trainable_report.architecture_audit.decision_level_hard_abstention == true
  and .trainable_report.architecture_audit.ptv3_backbone_zero_exact_frozen_baseline == true
  and .final_causal_evaluation == null
' "$output/training_report.json" >/dev/null

printf 'ObjectNav v169 selective candidate PoE architecture smoke: PASS\n'
