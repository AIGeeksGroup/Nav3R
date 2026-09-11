#!/usr/bin/env bash
set -euo pipefail

# Architecture/gradient smoke only.  The frozen v140 checkpoint is accepted
# under the user's explicit geometry-specific override; its original full
# strict gate remains recorded as failed.  Controls are evaluated only after
# checkpoint freezing and are never used for selection or optimization.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${OBJECTNAV_V159_CODE:-$root/runtime/staging/v159_v140_online_bridge_20260819}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker="$runtime/ptv3/objectnav_v140_geometric_shell_accum8_seed777_20260818"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="${OBJECTNAV_V159_OUTPUT:-$runtime/ptv3/objectnav_v159_v140_query_bridge_smoke_r5_seed777_20260819}"
gpu="${OBJECTNAV_V159_GPU:-6}"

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
  --fusion-mode objectnav_v159 \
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
  --ground-loss-weight 1 --decision-loss-weight 1 \
  --checkpoint-selection loss --multi-positive-ground-loss listwise \
  --raw-gate-warmup-steps 1 \
  --architecture-smoke-use-final-state \
  --defer-external-causal-evaluation \
  --device cuda:0
trainer_rc=$?
set -e

# A two-step smoke may fail efficacy gates (exit 3); architecture and frozen
# integrity must still be complete and independently auditable.
if [[ "$trainer_rc" -ne 0 && "$trainer_rc" -ne 3 ]]; then
  exit "$trainer_rc"
fi

jq -e '
  .schema == "nav3r-mtu3d-ptv3-v140-geometric-shell-query-fusion-training/v159"
  and .formal_hm3d_validation_touched == false
  and .controls_used_for_training == false
  and .controls_used_for_checkpoint_selection == false
  and .v159_user_approved_v140_source_acceptance.passed == true
  and .v159_user_approved_v140_source_acceptance.strict_information_gate_originally_passed == false
  and .optimizer_steps == 2
  and .frozen_integrity.mtu3d_state_unchanged == true
  and .frozen_integrity.point_ranker_state_unchanged_or_absent == true
  and .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true
  and .frozen_integrity.trainable_bridge_state_changed == true
  and .frozen_integrity.nonzero_bridge_gradient_steps_positive == true
  and .architecture_smoke_use_final_state == true
  and .v159_dynamic_query_audit.correct_query_delta_nonzero == true
  and .v159_dynamic_query_audit.ptv3_zero_query_delta_exact_zero == true
  and .v159_dynamic_query_audit.ptv3_zero_ground_logits_exact_cached_baseline == true
  and .v159_dynamic_query_audit.ptv3_zero_decision_logits_exact_cached_baseline == true
  and .trainable_report.architecture_audit.candidate_local_geometric_context_used == true
  and .trainable_report.architecture_audit.per_candidate_features_preserved == true
  and .final_causal_evaluation == null
' "$output/training_report.json" >/dev/null

printf 'ObjectNav v159 frozen-v140 layer3-to-layer4 architecture smoke: PASS\n'
