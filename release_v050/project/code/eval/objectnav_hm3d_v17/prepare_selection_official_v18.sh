#!/usr/bin/env bash
set -euo pipefail

# Freeze the confirmatory 12-episode panel before looking at any v18 policy
# result. Official ObjectNav episodes are not filtered by Nav3R's former
# 0.1-mm snap rule; snap offsets and geodesic reachability remain audit fields.
ROOT=/mnt/einsia/aws01-nvme/einsia-shared/homes/gaomingju/workspace/physbench_nav3r_objectnav_20260814
RUNTIME="$ROOT/runtime"
CODE="$ROOT/code"
PROTO="$CODE/eval/objectnav_hm3d_v17"
DRIVER="$RUNTIME/physbench_envs/envs/physbench-objectnav-habitat39/bin/python"
DEV_SELECTION="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_baseline_alignment_v11_20260815/selection.json"
OLD_FORMAL="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_nav3r_heldout_v15_20260815/selection.json"
OLD_GGF="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_nav3r_ggf_v16_20260815/selection.json"
MODEL_ROOT="$RUNTIME/ptv3/official_ovon_world_v10"
FINAL="$RUNTIME/objectnav_hm3d_v2/formal_mtu3d_point_memory_lora_v18_20260815"

export CUDA_VISIBLE_DEVICES="${1:-4}"
export PYTHONPATH="$ROOT/code"
export MAGNUM_LOG=quiet
export HABITAT_SIM_LOG=quiet
mkdir -p "$FINAL"

exec "$DRIVER" "$PROTO/run_mtu3d_objectnav_ggf.py" \
  --root "$ROOT/code" \
  --dataset-root "$RUNTIME/habitat/data/datasets/objectnav_hm3d_v2" \
  --scene-root "$RUNTIME/habitat/data/scene_datasets/hm3d" \
  --split val \
  --selection "$FINAL/selection.json" \
  --exclude-selection "$DEV_SELECTION" \
  --exclude-selection "$OLD_FORMAL" \
  --exclude-selection "$OLD_GGF" \
  --exclude-model-result "$MODEL_ROOT/seed42/result.json" \
  --exclude-model-result "$MODEL_ROOT/seed123/result.json" \
  --exclude-model-result "$MODEL_ROOT/seed777/result.json" \
  --output-root "$FINAL" \
  --episode-count 12 \
  --maximum-episodes-per-scene 2 \
  --selection-seed 20260818 \
  --gpu-index 0 \
  --sensor-width 64 \
  --sensor-height 64 \
  --hfov-deg 42 \
  --maximum-navmesh-snap-m inf \
  --selection-only
