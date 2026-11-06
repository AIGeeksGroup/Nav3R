#!/usr/bin/env bash
set -euo pipefail

# Architecture/training smoke only: one train row per scene and one optimizer
# step.  Controls are evaluated only after freezing on the held-out HM3D-train
# selection scenes; they are never used for checkpoint selection.  This output
# is an architecture smoke, never an efficacy result, and may not be deployed.
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
labels="$runtime/objectnav_hm3d_v2/online_candidate_v49_rotation_reset_official600_15way_20260817/multi_positive_v86_20260817/teacher_labels_multi_positive_v86.jsonl"
ranker="$runtime/ptv3/objectnav_v128_positive_mass_accum8_v107_seed777_20260818"
task="$runtime/ptv3/objectnav_v132_goal_prompt_positive_mass_rank64_seed20260826_20260818"
output="$runtime/ptv3/objectnav_v152_advantage_query_smoke_seed777_20260818"

test -s "$labels"
test -s "$ranker/best_point_ranker.pt"
test -s "$ranker/training_report.json"
test -s "$task/best_objectnav_task_adapter.pt"
test -s "$task/training_report.json"
mkdir -p "$output"

export PYTHONPATH="$code"
export MTU3D_QUERY_ONLY=1
export MTU3D_OFFLINE_CHECKPOINT_INIT=1
export CUDA_VISIBLE_DEVICES=6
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
  --fusion-mode objectnav_v152 \
  --shared-task-adapter "$task/best_objectnav_task_adapter.pt" \
  --shared-task-report "$task/training_report.json" \
  --allow-user-approved-shared-task-ground-shortfall \
  --label "$labels" \
  --output-dir "$output" \
  --seed 777 --steps 2 --selection-interval 1 \
  --selection-scene-count 29 --fold-count 1 --fold-index 0 \
  --maximum-decisions-per-scene 4 \
  --bridge-learning-rate 0.0002 --gate-learning-rate 0.001 \
  --ranking-weight 0.5 --ranking-margin 0.20 \
  --point-aux-weight 0 --semantic-aux-weight 0 \
  --ground-loss-weight 1 --decision-loss-weight 1 \
  --checkpoint-selection loss --multi-positive-ground-loss listwise \
  --causal-hard-negative-weight 1.0 \
  --control-abstention-weight 2.0 \
  --harmful-override-weight 4.0 \
  --causal-hard-negative-margin 0.05 \
  --device cuda:0
trainer_rc=$?
set -e

# The trainer exits 3 when the deliberately tiny smoke does not pass the
# efficacy gate.  That is acceptable here; the smoke is successful only if
# the actual two-step gradient path, frozen-state invariants, and zero-control
# identity all pass.  Efficacy remains the responsibility of the long
# HM3D-train/held-out-train run.
if [[ "$trainer_rc" -ne 0 && "$trainer_rc" -ne 3 ]]; then
  exit "$trainer_rc"
fi

jq -e '
  .schema == "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152"
  and .formal_hm3d_validation_touched == false
  and .controls_used_for_checkpoint_selection == false
  and .v152_train_only_controls_used_for_optimization == true
  and .optimizer_steps == 2
  and .frozen_integrity.mtu3d_state_unchanged == true
  and .frozen_integrity.point_ranker_state_unchanged_or_absent == true
  and .frozen_integrity.shared_point_free_task_adapter_state_unchanged == true
  and .frozen_integrity.trainable_bridge_state_changed == true
  and .frozen_integrity.nonzero_bridge_gradient_steps_positive == true
  and .final_causal_evaluation.strict_bridge_gate.ptv3_zero_exact_cached_baseline_every_record == true
' "$output/training_report.json" >/dev/null
printf 'ObjectNav v152 advantage-query architecture smoke: PASS\n'
