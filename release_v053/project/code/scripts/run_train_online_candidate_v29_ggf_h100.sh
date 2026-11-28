#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: run_train_online_candidate_v29_ggf_h100.sh SEED GPU}"
gpu="${2:?usage: run_train_online_candidate_v29_ggf_h100.sh SEED GPU}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V29_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v28_semantic_20260816}"
output_root="${OBJECTNAV_V29_TRAIN_ROOT:-$runtime/ptv3/candidate_local_online_v29_mv_aligned_20260816}"
output="$output_root/seed${seed}"
steps="${OBJECTNAV_V29_TRAIN_STEPS:-1000}"
selection_interval="${OBJECTNAV_V29_SELECTION_INTERVAL:-50}"
selection_scene_count="${OBJECTNAV_V29_SELECTION_SCENE_COUNT:-4}"
adapter_lr="${OBJECTNAV_V29_ADAPTER_LR:-1e-4}"
gate_lr="${OBJECTNAV_V29_GATE_LR:-5e-4}"

label="${OBJECTNAV_V29_LABEL:-$capture/teacher_labels_complete30.jsonl}"
test -s "$label"
mkdir -p "$output"
export CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$code:$code/third_party/MTU3D"
export HF_HOME="$runtime/physbench_envs/hf_home"
export TORCH_HOME="$runtime/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
export CUBLAS_WORKSPACE_CONFIG=:4096:8

exec "$python" "$code/scripts/train_online_candidate_local_ptv3_mtu3d_v26.py" \
  --adapter-version v29 \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --steps "$steps" \
  --selection-interval "$selection_interval" \
  --selection-scene-count "$selection_scene_count" \
  --maximum-decisions-per-scene 20 \
  --adapter-lr "$adapter_lr" \
  --gate-lr "$gate_lr" \
  --raw-aux-weight 0.25 \
  --control-consistency-weight 2.0 \
  --causal-contrast-weight 2.0 \
  --causal-margin 0.05
