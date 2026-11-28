#!/usr/bin/env bash
set -euo pipefail

fold="${1:-0}"
gpu="${2:-3}"
root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${VLNCE_CODE_ROOT:-$root/code}"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${VLNCE_V61_CAPTURE_ROOT:-$runtime/vlnce/nav3r_v61_instruction_fusion_20260817/train_capture}"
output_root="${VLNCE_V61_TASK_ROOT:-$runtime/ptv3/vlnce_v61_task_adapter_oof5_20260817}"
output="$output_root/fold${fold}"
label="$capture/teacher_labels_complete180.jsonl"
fold_count="${VLNCE_V61_FOLD_COUNT:-5}"
selection_scenes="${VLNCE_V61_SELECTION_SCENE_COUNT:-12}"

for file in "$label" "$capture/cache_audit.json" \
  "$capture/semantic_binding_audit.json" \
  "$capture/zplusm_quality_complete180.json" \
  "$capture/training_chain_audit.json"; do
  test -s "$file"
done
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
export PYTHONPATH="$code:$code/third_party/MTU3D"
exec "$python" "$code/scripts/train_frozen_mtu3d_vln_task_adapter_v31.py" \
  --project-root "$code" --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint \
    "$runtime/mtu3d/checkpoints/stage2-fine-tune-sg3d/pytorch_model.bin" \
  --stage2-checkpoint-profile sg3d --label "$label" \
  --output-dir "$output" --seed "$((2026081600 + fold))" \
  --steps "${VLNCE_V61_TASK_STEPS:-2000}" --selection-interval 100 \
  --selection-scene-count "$selection_scenes" \
  --fold-count "$fold_count" --fold-index "$fold" \
  --maximum-decisions-per-scene 20 \
  --rank 32
