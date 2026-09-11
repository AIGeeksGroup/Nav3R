#!/usr/bin/env bash
set -euo pipefail

mode="${1:?usage: run_vlnce_mtu3d_ab_h100.sh select-train|select-dev|select-val|run POLICY GPU INDICES SHARD}"
policy="${2:-mtu3d_baseline}"
gpu="${3:-3}"
indices="${4:-0}"
shard="${5:-0}"

root=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
code="${VLNCE_CODE_ROOT:-$root/code}"
runtime="$root/runtime"
driver="$runtime/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
worker="$runtime/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
vln="$runtime/physbench_vlnce"
dataset_root="$vln/data/datasets/vlnnav/r2r"
preprocessed_root="$vln/data/datasets/R2R_VLNCE_v1-3_preprocessed"
scene_root="$vln/data/scene_datasets"
exp="${VLNCE_EXP_ROOT:-$runtime/vlnce/nav3r_v30_20260816}"
train_selection="${VLNCE_TRAIN_SELECTION:-$exp/train_selection180.json}"
dev_selection="${VLNCE_DEV_SELECTION:-$exp/val_seen_selection12.json}"
val_selection="${VLNCE_VAL_SELECTION:-$exp/val_unseen_selection60.json}"
adapter="${VLNCE_ADAPTER:-$runtime/ptv3/vlnce_candidate_local_online_v31_sg3d_20260816/seed42/best_adapter.pt}"
default_task_adapter="$runtime/ptv3/vlnce_task_adapter_v31_sg3d_20260816/best_task_adapter.pt"
task_adapter="${VLNCE_TASK_ADAPTER:-}"
if [[ "${VLNCE_DISABLE_TASK_ADAPTER:-0}" != 1 && -z "$task_adapter" && -s "$default_task_adapter" ]]; then
  task_adapter="$default_task_adapter"
fi
task_adapter_args=()
if [[ -n "$task_adapter" ]]; then
  test -s "$task_adapter"
  task_adapter_args=(--task-adapter "$task_adapter")
fi
baseline_adapter_placeholder="$runtime/ptv3/candidate_local_v25/seed42/best_adapter.pt"
stage2_checkpoint="${VLNCE_STAGE2_CHECKPOINT:-$runtime/mtu3d/checkpoints/stage2-fine-tune-sg3d/pytorch_model.bin}"
stage2_profile="${VLNCE_STAGE2_PROFILE:-sg3d}"
control="${VLNCE_POINT_CONTROL:-none}"
wrong_scene_bank="${VLNCE_WRONG_SCENE_BANK:-}"
wrong_scene_args=()
if [[ "$control" == wrong_scene_* ]]; then
  test -s "$wrong_scene_bank"
  wrong_scene_args=(--wrong-scene-bank "$wrong_scene_bank")
elif [[ -n "$wrong_scene_bank" ]]; then
  printf 'VLNCE_WRONG_SCENE_BANK is valid only for wrong_scene controls\n' >&2
  exit 2
fi

mkdir -p "$exp"
export CUDA_VISIBLE_DEVICES="$gpu"
# The isolated staging contains Nav3R/MTU3D changes, while the immutable
# Stream3R/ZPlusM source remains under the original release root.  Both are
# required whenever training capture enables the reconstruction provider.
export PYTHONPATH="$code:$root/code"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export HF_HOME="$runtime/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$runtime/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

if [[ "$mode" == select-train ]]; then
  exec "$driver" "$code/scripts/prepare_vlnce_selection.py" \
    --dataset "$dataset_root/train/train.json.gz" \
    --scene-root "$scene_root" --split train \
    --episode-count 180 --maximum-episodes-per-scene 3 \
    --seed 20260816 --gpu-index 0 --output "$train_selection"
fi
if [[ "$mode" == select-val ]]; then
  exec "$driver" "$code/scripts/prepare_vlnce_selection.py" \
    --dataset "$dataset_root/val_unseen/val_unseen.json.gz" \
    --scene-root "$scene_root" --split val_unseen \
    --episode-count 60 --maximum-episodes-per-scene 6 \
    --seed 20260816 --gpu-index 0 --output "$val_selection"
fi
if [[ "$mode" == select-dev ]]; then
  exec "$driver" "$code/scripts/prepare_vlnce_selection.py" \
    --dataset "$dataset_root/val_seen/val_seen.json.gz" \
    --scene-root "$scene_root" --split val_seen \
    --episode-count 12 --maximum-episodes-per-scene 2 \
    --seed 20260816 --gpu-index 0 --output "$dev_selection"
fi
if [[ "$mode" != run ]]; then
  printf 'invalid mode: %s\n' "$mode" >&2
  exit 2
fi
if [[ "$policy" != mtu3d_baseline && "$policy" != nav3r_zplusm_mtu3d ]]; then
  printf 'invalid policy: %s\n' "$policy" >&2
  exit 2
fi

split="${VLNCE_SPLIT:-val_unseen}"
selection="$val_selection"
capture_args=()
if [[ "$split" == train ]]; then
  selection="$train_selection"
  if [[ -n "${VLNCE_CAPTURE_TRAINING_ROOT:-}" ]]; then
    # Collect all 180 selected train episodes (five 36-episode shards).  Extra
    # trajectories in repeated scenes provide independent temporal states for
    # scene-balanced caps and the wrong-cloud bank.
    train_max_shard="${VLNCE_TRAIN_MAX_SHARD:-4}"
    if (( shard > train_max_shard )); then
      printf 'skip redundant VLN-CE train shard %s (maximum %s)\n' \
        "$shard" "$train_max_shard"
      exit 0
    fi
    capture_args=(--capture-training-root "$VLNCE_CAPTURE_TRAINING_ROOT")
  fi
elif [[ "$split" == val_seen ]]; then
  selection="$dev_selection"
elif [[ "$split" != val_unseen ]]; then
  printf 'invalid VLNCE_SPLIT: %s\n' "$split" >&2
  exit 2
fi
test -s "$selection"
if [[ "$policy" == mtu3d_baseline && ! -s "$adapter" ]]; then
  # The worker CLI has one common interface, but the baseline branch never
  # loads or applies adapter weights.  Use an existing file only to satisfy
  # that interface; the output provenance records that point fusion is off.
  adapter="$baseline_adapter_placeholder"
fi
test -s "$adapter"
out="$exp/${split}_${policy}_shard${shard}"
mkdir -p "$out"

exec "$driver" "$code/scripts/run_mtu3d_objectnav_ab.py" \
  --task vlnce --root "$code" --dataset-root "$dataset_root" \
  --scene-root "$scene_root" --split "$split" --selection "$selection" \
  --vlnce-gt-path "$preprocessed_root/$split/${split}_gt.json.gz" \
  --output-root "$out" --policy "$policy" --indices "$indices" \
  --candidate-local-control-mode "$control" \
  "${wrong_scene_args[@]}" \
  --gpu-index 0 --sensor-width 224 --sensor-height 224 \
  --depth-sensor-width 256 --depth-sensor-height 256 --hfov-deg 90 \
  --max-steps 500 --initial-scan-turns 24 --initial-scan-turn-degrees 15 \
  --zplusm-reconstruction-window "${VLNCE_ZPLUSM_RECONSTRUCTION_WINDOW:-2}" \
  --observation-window 8 \
  --zplusm-rejection-state-policy reset_before_rotation_after_rejection \
  --maximum-navmesh-snap-m inf --maximum-navmesh-horizontal-snap-m 0.0001 \
  --navmesh-alignment-audit-m 0.0001 --maximum-initial-scan-displacement-m 0.0001 \
  --decision-interval 0 --success-distance 3.0 \
  --move-forward-step 0.25 --minimum-forward-displacement 0.05 \
  --navigation-turn-degrees 15 --turn-threshold-deg 8 \
  --video-fps 6 "${capture_args[@]}" \
  --mtu3d-python "$worker" --worker-script "$code/scripts/mtu3d_objectnav_worker.py" \
  --mtu3d-root "$code/third_party/MTU3D" \
  --stage1-checkpoint "$runtime/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
  --stage2-checkpoint "$stage2_checkpoint" \
  --stage2-checkpoint-profile "$stage2_profile" \
  --sonata-checkpoint "$runtime/ptv3/checkpoints/sonata.pth" \
  "${task_adapter_args[@]}" \
  --adapter "$adapter" --fastsam-checkpoint "$runtime/fastsam/checkpoints/FastSAM-x.pt" \
  --sonata-source "$runtime/ptv3/sonata" --fastsam-source-parent "$code/third_party" \
  --zplusm-weights "$runtime/zplusm/checkpoints/model.safetensors" \
  --mvsplat-checkpoint "$runtime/mvsplat/checkpoints/re10k.ckpt" \
  --mvsplat-config "$runtime/mvsplat/configs/costvolume_re10k.yaml" \
  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME"
