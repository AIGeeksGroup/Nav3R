#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="$ROOT/runtime/ptv3/conda_env/bin/python"
SCENE_ID="${ZPLUSM_GEOMETRY_SCENE_ID:-1xGrZPxG1Hz}"
SOURCE="$ROOT/runtime/ptv3/reconstructed_hm3d_coverage_fix_full_rgb_2000000/scans_train/$SCENE_ID"

cd "$ROOT"
for MAX_POINTS in 0 32768; do
  if [[ "$MAX_POINTS" == "0" ]]; then
    TAG="known_camera_full"
  else
    TAG="known_camera_${MAX_POINTS}"
  fi
  TARGET="$ROOT/runtime/ptv3/reconstructed_hm3d_${TAG}/scans_train/$SCENE_ID"
  STATUS="$ROOT/runtime/ptv3/status/zplusm_pointcloud_geometry_${TAG}_${SCENE_ID}.json"
  mkdir -p "$TARGET"
  cp "$SOURCE/provenance.json" "$TARGET/provenance.json"
  cp "$SOURCE/sim3_alignment.json" "$TARGET/source_sim3_alignment.json"
  "$PYTHON" scripts/calibrate_zplusm_scene_package.py \
    --input-package "$SOURCE/zplusm_scene_input.npz" \
    --provenance "$SOURCE/provenance.json" \
    --alignment "$SOURCE/sim3_alignment.json" \
    --output-package "$TARGET/zplusm_scene_input.npz" \
    --output-manifest "$TARGET/known_camera_calibration.json" \
    --output-alignment "$TARGET/sim3_alignment.json" \
    --max-points "$MAX_POINTS"
  if ! "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
    --reconstruction-root "$ROOT/runtime/ptv3/reconstructed_hm3d_${TAG}/scans_train" \
    --processed-root runtime/ptv3/data/processed_hm3d_official_train \
    --scene-id "$SCENE_ID" \
    --output "$STATUS"; then
    true
  fi
done

"$PYTHON" - <<'PY'
import json
from pathlib import Path

root = Path("runtime/ptv3/status")
scene = "1xGrZPxG1Hz"
for tag in ("known_camera_full", "known_camera_32768"):
    path = root / f"zplusm_pointcloud_geometry_{tag}_{scene}.json"
    payload = json.loads(path.read_text())
    item = payload["scenes"][0]
    metric = item["metrics"]
    print(json.dumps({
        "tag": tag,
        "status": payload["status"],
        "points": item["reconstruction_input_points"],
        "accuracy_median_m": metric["accuracy_m"]["median"],
        "completeness_median_m": metric["completeness_m"]["median"],
        "fscore_0.10m": metric["thresholds"]["0.10m"]["fscore"],
        "fscore_0.20m": metric["thresholds"]["0.20m"]["fscore"],
    }))
PY
