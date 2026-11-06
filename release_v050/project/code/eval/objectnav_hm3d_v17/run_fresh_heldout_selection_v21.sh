#!/usr/bin/env bash
set -euo pipefail

GPU="${1:-7}"
EPISODE_COUNT="${2:-36}"
CANDIDATES_PER_CATEGORY="${3:-20}"
MAX_EPISODES_PER_SCENE="${4:-3}"

ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
CODE="$ROOT/code"
RUNTIME="$ROOT/runtime"
PROTO="$CODE/eval/objectnav_hm3d_v17"
PYTHON="$RUNTIME/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
EXP="${OBJECTNAV_FRESH_HELDOUT_ROOT:-$RUNTIME/objectnav_hm3d_v2/fresh_heldout_v21_20260815}"
OLD_REGRESSION_SELECTION="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_point_memory_lora_v18_20260815/selection.json"
DEVELOPMENT_SELECTION="$RUNTIME/objectnav_hm3d_v2/online_training_v20_20260815/train_selection.json"

test -s "$OLD_REGRESSION_SELECTION"
test -s "$DEVELOPMENT_SELECTION"
mkdir -p "$EXP"
export CUDA_VISIBLE_DEVICES="$GPU"
export PYTHONPATH="$CODE"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet

"$PYTHON" "$PROTO/run_mtu3d_objectnav_ggf.py" \
  --root "$CODE" \
  --dataset-root "$RUNTIME/habitat/data/datasets/objectnav_hm3d_v2" \
  --scene-root "$RUNTIME/habitat/data/scene_datasets/hm3d" \
  --split val --selection "$EXP/selection.json" \
  --episode-count "$EPISODE_COUNT" --selection-seed 20260821 \
  --gpu-index 0 --selection-candidates-per-category "$CANDIDATES_PER_CATEGORY" \
  --maximum-episodes-per-scene "$MAX_EPISODES_PER_SCENE" \
  --sensor-width 480 --sensor-height 640 --hfov-deg 42 \
  --maximum-navmesh-snap-m inf \
  --exclude-selection "$OLD_REGRESSION_SELECTION" \
  --exclude-selection "$DEVELOPMENT_SELECTION" \
  --output-root "$EXP/selection_audit" --selection-only

sha256sum "$EXP/selection.json" | awk '{print $1}' \
  > "$EXP/selection.file.sha256"
