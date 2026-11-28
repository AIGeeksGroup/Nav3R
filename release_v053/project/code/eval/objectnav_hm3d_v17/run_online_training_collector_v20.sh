#!/usr/bin/env bash
set -euo pipefail

MODE="${1:?usage: run_online_training_collector_v20.sh select|run GPU [INDICES] [SHARD] [MAX_STEPS]}"
GPU="${2:-7}"
INDICES="${3:-0}"
SHARD="${4:-0}"
MAX_STEPS="${5:-250}"

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/code"
RUNTIME="$ROOT/runtime"
PROTO="$CODE/eval/objectnav_hm3d_v17"
DRIVER="$RUNTIME/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
WORKER="$RUNTIME/physbench_envs/envs/physbench-objectnav-mtu3d/bin/python"
EXP="${OBJECTNAV_TRAIN_EXP_ROOT:-$RUNTIME/objectnav_hm3d_v2/online_training_v20_20260815}"
SELECTION="$EXP/train_selection.json"
ADAPTER="${OBJECTNAV_ADAPTER:-$RUNTIME/ptv3/point_memory_lora_v19_localcausal/seed42/best_adapter.pt}"
FINAL_SELECTION="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_point_memory_lora_v18_20260815/selection.json"
SPLIT="${OBJECTNAV_TRAIN_SPLIT:-val}"
ROLE="${OBJECTNAV_TRAIN_ROLE:-scene_disjoint_val_development}"
CANDIDATES_PER_CATEGORY="${OBJECTNAV_SELECTION_CANDIDATES_PER_CATEGORY:-8}"

mkdir -p "$EXP"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
export HF_HOME="$RUNTIME/physbench_envs/hf_home"
export TRANSFORMERS_CACHE="$HF_HOME/hub"
export TORCH_HOME="$RUNTIME/physbench_envs/torch_home"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false

COMMON=(
  --root "$CODE"
  --dataset-root "$RUNTIME/habitat/data/datasets/objectnav_hm3d_v2"
  --scene-root "$RUNTIME/habitat/data/scene_datasets/hm3d"
  --split "$SPLIT" --selection "$SELECTION"
  --episode-count 12 --selection-seed 20260820 --gpu-index 0
  --selection-candidates-per-category "$CANDIDATES_PER_CATEGORY"
  --sensor-width 480 --sensor-height 640 --hfov-deg 42
  --maximum-navmesh-snap-m inf
)

if [[ "$MODE" == select ]]; then
  EXCLUSION_ARGS=()
  if [[ "$ROLE" == scene_disjoint_val_development ]]; then
    test -s "$FINAL_SELECTION"
    EXCLUSION_ARGS+=(--exclude-selection "$FINAL_SELECTION")
  fi
  exec "$DRIVER" "$PROTO/run_mtu3d_objectnav_ggf.py" \
    "${COMMON[@]}" "${EXCLUSION_ARGS[@]}" \
    --output-root "$EXP/selection" --selection-only
fi
if [[ "$MODE" != run ]]; then
  printf 'invalid mode: %s\n' "$MODE" >&2
  exit 2
fi

test -s "$SELECTION"
test -s "$ADAPTER"
ROLE_ARGS=(--training-collection-role "$ROLE")
if [[ "$ROLE" == scene_disjoint_val_development ]]; then
  test -s "$FINAL_SELECTION"
  ROLE_ARGS+=(--heldout-selection "$FINAL_SELECTION")
fi
OUT="$EXP/shard${SHARD}"
mkdir -p "$OUT"
exec "$DRIVER" "$PROTO/run_mtu3d_objectnav_ggf.py" \
  "${COMMON[@]}" --output-root "$OUT" \
  --policy nav3r_zplusm_mtu3d --indices "$INDICES" \
  --max-steps "$MAX_STEPS" \
  --initial-scan-turns 12 --initial-scan-turn-degrees 30 \
  --official-frontier-map-resolution 512 \
  --official-frontier-area-m2 9 \
  --official-visibility-radius-m 3 \
  --official-max-goto-views 6 \
  --zplusm-reconstruction-window 2 \
  --decision-interval 0 --observation-window 8 \
  --success-distance 0.10 --move-forward-step 0.25 \
  --minimum-forward-displacement 0.05 \
  --navigation-turn-degrees 30 --turn-threshold-deg 16 \
  --video-fps 6 \
  --training-cache-root "$EXP/decision_caches" \
  --teacher-label-output "$OUT/teacher_labels.jsonl" \
  "${ROLE_ARGS[@]}" \
  --collector-baseline-policy --teacher-object-distance-m 1.0 \
  --mtu3d-python "$WORKER" \
  --worker-script "$PROTO/mtu3d_objectnav_worker.py" \
  --mtu3d-root "$CODE/third_party/MTU3D" \
  --stage1-checkpoint "$RUNTIME/mtu3d/checkpoints/stage1-pretrain-all/pytorch_model.bin" \
  --stage2-checkpoint "$RUNTIME/mtu3d/checkpoints/stage2-fine-tune-ovon/pytorch_model.bin" \
  --sonata-checkpoint "$RUNTIME/ptv3/checkpoints/sonata.pth" \
  --adapter "$ADAPTER" \
  --fastsam-checkpoint "$RUNTIME/fastsam/checkpoints/FastSAM-x.pt" \
  --sonata-source "$RUNTIME/ptv3/sonata" \
  --fastsam-source-parent "$CODE/third_party" \
  --zplusm-weights "$RUNTIME/zplusm/checkpoints/model.safetensors" \
  --mvsplat-checkpoint "$RUNTIME/mvsplat/checkpoints/re10k.ckpt" \
  --mvsplat-config "$RUNTIME/mvsplat/configs/costvolume_re10k.yaml" \
  --hf-home "$HF_HOME" --torch-home "$TORCH_HOME"
