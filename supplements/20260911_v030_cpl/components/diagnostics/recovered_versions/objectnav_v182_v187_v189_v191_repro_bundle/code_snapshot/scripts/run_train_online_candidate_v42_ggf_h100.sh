#!/usr/bin/env bash
set -euo pipefail

seed="${1:?usage: run_train_online_candidate_v42_ggf_h100.sh SEED GPU}"
gpu="${2:?usage: run_train_online_candidate_v42_ggf_h100.sh SEED GPU}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="$root/code"
runtime="$root/runtime"
python="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
capture="${OBJECTNAV_V42_CAPTURE_ROOT:-$runtime/objectnav_hm3d_v2/online_candidate_v30_mtu3d_official120_20260816}"
output_root="${OBJECTNAV_V42_TRAIN_ROOT:-$runtime/ptv3/candidate_local_final_query_lora_aux_v42_20260816}"
output="$output_root/seed${seed}"
steps="${OBJECTNAV_V42_TRAIN_STEPS:-800}"
adapter_lr="${OBJECTNAV_V42_ADAPTER_LR:-3e-4}"
gate_lr="${OBJECTNAV_V42_GATE_LR:-5e-4}"
point_aux_weight="${OBJECTNAV_V42_POINT_AUX_WEIGHT:-1.0}"
aux_control_weight="${OBJECTNAV_V42_AUX_CONTROL_WEIGHT:-2.0}"
fold_count="${OBJECTNAV_V42_FOLD_COUNT:-1}"
fold_index="${OBJECTNAV_V42_FOLD_INDEX:-0}"
checkpoint="$runtime/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin"

extra_args=(--fold-count "$fold_count" --fold-index "$fold_index")
if [[ "${OBJECTNAV_V42_SKIP_FINAL_TRAINING_METRICS:-0}" == "1" ]]; then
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
  --adapter-version v42 --project-root "$code" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage2-checkpoint "$checkpoint" --stage2-checkpoint-profile ovon \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  --label "$capture/teacher_labels_complete120.jsonl" --output-dir "$output" \
  --seed "$seed" --steps "$steps" --selection-interval 100 \
  --selection-scene-count 20 --maximum-decisions-per-scene 20 \
  --adapter-lr "$adapter_lr" --gate-lr "$gate_lr" --raw-aux-weight 0.5 \
  --point-aux-weight "$point_aux_weight" \
  --aux-control-contrast-weight "$aux_control_weight" \
  --control-consistency-weight 2.0 --causal-contrast-weight 3.0 \
  --causal-margin 0.05 "${extra_args[@]}"
