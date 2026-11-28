#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: run_train_online_candidate_v31_ggf_h100.sh SEED GPU}"
gpu="${2:?usage: run_train_online_candidate_v31_ggf_h100.sh SEED GPU}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V31_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v30_mtu3d_official120_20260816}"
output_root="${OBJECTNAV_V31_TRAIN_ROOT:-$runtime/ptv3/candidate_local_online_v31_mtu3d_official_20260816}"
output="$output_root/seed${seed}"
steps="${OBJECTNAV_V31_TRAIN_STEPS:-2500}"
fold_count="${OBJECTNAV_V31_FOLD_COUNT:-1}"
fold_index="${OBJECTNAV_V31_FOLD_INDEX:-0}"
checkpoint="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"

extra_args=(--fold-count "$fold_count" --fold-index "$fold_index")
if [[ "${OBJECTNAV_V31_SKIP_FINAL_TRAINING_METRICS:-0}" == "1" ]]; then
  extra_args+=(--skip-final-training-metrics)
fi

test -s "$capture/teacher_labels_complete120.jsonl"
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
  --adapter-version v31 --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$checkpoint" --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --label "$capture/teacher_labels_complete120.jsonl" --output-dir "$output" \
  --seed "$seed" --steps "$steps" --selection-interval 100 \
  --selection-scene-count 20 --maximum-decisions-per-scene 20 \
  --adapter-lr 1e-4 --gate-lr 5e-4 --raw-aux-weight 0.25 \
  --control-consistency-weight 2.0 --causal-contrast-weight 2.0 \
  --causal-margin 0.05 "${extra_args[@]}"
