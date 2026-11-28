#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: run_train_vlnce_candidate_v30_h100.sh SEED GPU}"
gpu="${2:?usage: run_train_vlnce_candidate_v30_h100.sh SEED GPU}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${VLNCE_V30_CAPTURE_ROOT:-$runtime/vlnce/nav3r_v30_20260816/train_capture}"
output_root="${VLNCE_V30_TRAIN_ROOT:-$runtime/ptv3/vlnce_candidate_local_online_v31_sg3d_20260816}"
output="$output_root/seed${seed}"
label="${VLNCE_V30_LABEL:-$capture/teacher_labels_complete72.jsonl}"
task_adapter="${VLNCE_V31_TASK_ADAPTER:?set VLNCE_V31_TASK_ADAPTER to the frozen point-free VLN task adapter}"
stage2_checkpoint="${VLNCE_V30_STAGE2_CHECKPOINT:?set VLNCE_V30_STAGE2_CHECKPOINT to the locked MTU3D checkpoint}"
stage2_profile="${VLNCE_V30_STAGE2_PROFILE:?set VLNCE_V30_STAGE2_PROFILE to the locked checkpoint profile}"
steps="${VLNCE_V30_TRAIN_STEPS:-3000}"

test -s "$label"
test -s "$task_adapter"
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
  --adapter-version v31 \
  --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$stage2_checkpoint" \
  --stage2-checkpoint-profile "$stage2_profile" \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --task-adapter "$task_adapter" \
  --label "$label" \
  --output-dir "$output" \
  --seed "$seed" \
  --steps "$steps" \
  --selection-interval 100 \
  --selection-scene-count 12 \
  --maximum-decisions-per-scene 20 \
  --adapter-lr 1e-4 \
  --gate-lr 5e-4 \
  --raw-aux-weight 0.25 \
  --control-consistency-weight 2.0 \
  --causal-contrast-weight 2.0 \
  --causal-margin 0.05
