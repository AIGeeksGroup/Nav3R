#!/usr/bin/env bash
set -euo pipefail

ROOT="/opt/data/gaomingju/Nav3R0805"
PYTHON="$ROOT/runtime/ptv3/conda_env/bin/python"
SCENE_ID="${ZPLUSM_GEOMETRY_SCENE_ID:-1xGrZPxG1Hz}"
PHYSICAL_GPU="${ZPLUSM_GEOMETRY_GPU:-0}"
NAVR1_MAX_POINTS="${ZPLUSM_GEOMETRY_NAVR1_MAX_POINTS:-32768}"
RUN_MODE="${ZPLUSM_GEOMETRY_RUN_MODE:-causal}"
PRIOR_SOURCE="${ZPLUSM_GEOMETRY_PRIOR_SOURCE:-mvsplat}"
STAGE1_PAIR_MODE="${ZPLUSM_GEOMETRY_STAGE1_PAIR_MODE:-anchor_first}"
STAGE1_MAX_PAIRS="${ZPLUSM_GEOMETRY_STAGE1_MAX_PAIRS:-3}"
CONFIG_TAG="${ZPLUSM_GEOMETRY_CONFIG_TAG:-${NAVR1_MAX_POINTS}}"
OUTPUT_ROOT="$ROOT/runtime/ptv3/reconstructed_hm3d_coverage_fix_${CONFIG_TAG}"
STATUS="$ROOT/runtime/ptv3/status/zplusm_pointcloud_geometry_coverage_fix_${CONFIG_TAG}_${SCENE_ID}.json"

export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$ROOT/runtime/ptv3/hf_home"
export TORCH_HOME="$ROOT/runtime/ptv3/torch_home"

cd "$ROOT"

"$PYTHON" scripts/precompute_zplusm_ptv3_hm3d_scene.py \
  --data-root runtime/ptv3/data/processed_hm3d_official_train \
  --split scans_train \
  --scene-id "$SCENE_ID" \
  --max-frames 5 \
  --navr1-max-points "$NAVR1_MAX_POINTS" \
  --run-mode "$RUN_MODE" \
  --prior-source "$PRIOR_SOURCE" \
  --stage1-pair-mode "$STAGE1_PAIR_MODE" \
  --stage1-max-pairs "$STAGE1_MAX_PAIRS" \
  --frame-selection uniform \
  --output-root "$OUTPUT_ROOT" \
  --weights 20260723/model/model.safetensors \
  --alignment-manifest runtime/ptv3/alignment_manifest_17train_5val_final.json \
  --mvsplat-checkpoint 20260723/dependencies/mvsplat/re10k.ckpt \
  --mvsplat-config 20260723/dependencies/mvsplat/costvolume_re10k.yaml

SCENE_ROOT="$OUTPUT_ROOT/scans_train/$SCENE_ID"
"$PYTHON" scripts/evaluate_zplusm_habitat_sim3_alignment.py \
  --scene-package "$SCENE_ROOT/zplusm_scene_input.npz" \
  --provenance "$SCENE_ROOT/provenance.json" \
  --output "$SCENE_ROOT/sim3_alignment.json" \
  --max-rmse-m 0.25

if ! "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
  --reconstruction-root "$OUTPUT_ROOT/scans_train" \
  --processed-root runtime/ptv3/data/processed_hm3d_official_train \
  --scene-id "$SCENE_ID" \
  --output "$STATUS"; then
  # The JSON artifact is the source of truth even when a frozen gate fails.
  true
fi

"$PYTHON" - "$STATUS" <<'PY'
import json
import sys

result = json.load(open(sys.argv[1], encoding="utf-8"))
if not result.get("scenes"):
    raise SystemExit(f"Geometry evaluation produced no scenes: {result.get('errors', [])}")
scene = result["scenes"][0]
metric = scene["metrics"]
print(json.dumps({
    "status": result["status"],
    "scene_id": scene["scene_id"],
    "accuracy_median_m": metric["accuracy_m"]["median"],
    "completeness_median_m": metric["completeness_m"]["median"],
    "fscore_0.10m": metric["thresholds"]["0.10m"]["fscore"],
    "fscore_0.20m": metric["thresholds"]["0.20m"]["fscore"],
    "reconstruction_voxels": scene["reconstruction_voxels"],
}, indent=2))
PY
