#!/usr/bin/env bash
set -euo pipefail

seed="${1:-42}"
gpu="${2:-3}"
fold="${3:-0}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${VLNCE_V61_CAPTURE_ROOT:-$runtime/vlnce/nav3r_v61_instruction_fusion_20260817/train_capture}"
ranker_root="${VLNCE_V59_RANKER_ROOT:-$runtime/ptv3/vlnce_v59_instruction_ranker_oof5_three_seed_20260817}"
task_root="${VLNCE_V61_TASK_ROOT:-$runtime/ptv3/vlnce_v61_task_adapter_oof5_20260817}"
output_root="${VLNCE_V60_BRIDGE_ROOT:-$runtime/ptv3/vlnce_v60_instruction_bridge_oof5_three_seed_20260817}"
ranker="$ranker_root/seed${seed}/fold${fold}"
task_adapter="$task_root/fold${fold}/best_task_adapter.pt"
output="$output_root/seed${seed}/fold${fold}"
label="$capture/teacher_labels_complete180.jsonl"
fold_count="${VLNCE_V60_FOLD_COUNT:-5}"
selection_scenes="${VLNCE_V60_SELECTION_SCENE_COUNT:-12}"

for file in "$label" "$ranker/best_point_ranker.pt" \
  "$ranker/training_report.json" "$task_adapter"; do
  test -s "$file"
done
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$code:$code/third_party/MTU3D"
exec "$python" "$code/scripts/train_mtu3d_ptv3_pretrained_ranker_fusion_v44.py" \
  --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint \
    "$runtime/mtu3d/checkpoints/stage2-fine-tune-sg3d/pytorch_model.bin" \
  --stage2-checkpoint-profile sg3d \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --point-ranker-checkpoint "$ranker/best_point_ranker.pt" \
  --point-ranker-report "$ranker/training_report.json" \
  --shared-task-adapter "$task_adapter" --fusion-mode instruction_v60 \
  --label "$label" --output-dir "$output" --seed "$seed" \
  --steps "${VLNCE_V60_STEPS:-2000}" --selection-interval 250 \
  --selection-scene-count "$selection_scenes" \
  --fold-count "$fold_count" --fold-index "$fold" \
  --maximum-decisions-per-scene "${VLNCE_V60_MAX_DECISIONS_PER_SCENE:-5}" \
  --bridge-learning-rate 2e-4 --gate-learning-rate 1e-3 \
  --ranking-weight 0.5 --ranking-margin 0.20 --device cuda:0
