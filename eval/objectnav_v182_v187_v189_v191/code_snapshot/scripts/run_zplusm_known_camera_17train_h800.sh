#!/usr/bin/env bash
set -euo pipefail

ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="$ROOT/runtime/ptv3/conda_env/bin/python"
MANIFEST="$ROOT/runtime/ptv3/alignment_manifest_17train_5val_final.json"
PHYSICAL_GPU="${ZPLUSM_GEOMETRY_GPU:-0}"
RAW_TAG="full_rgb_2000000_17train"
RAW_ROOT="$ROOT/runtime/ptv3/reconstructed_hm3d_coverage_fix_${RAW_TAG}/scans_train"
CAL_ROOT="$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train"
STATE="$ROOT/runtime/ptv3/status/zplusm_known_camera_17train_batch.json"
FINAL="$ROOT/runtime/ptv3/status/zplusm_pointcloud_geometry_known_camera_rgb_scale_support2_005_dropfloor_17train.json"

cd "$ROOT"
mapfile -t SCENES < <(
  "$PYTHON" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["selected_train_scene_ids"]))' "$MANIFEST"
)
if [[ "${#SCENES[@]}" -ne 17 ]]; then
  echo "Expected 17 frozen training scenes, found ${#SCENES[@]}" >&2
  exit 2
fi

gpu_idle_sample() {
  local processes memory utilization
  processes="$(nvidia-smi -i "$PHYSICAL_GPU" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)"
  [[ -z "${processes//[[:space:]]/}" ]] || return 1
  IFS=, read -r memory utilization < <(
    nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
  )
  memory="${memory//[[:space:]]/}"
  utilization="${utilization//[[:space:]]/}"
  [[ "$memory" -lt 1536 && "$utilization" -lt 5 ]]
}

wait_for_clean_gpu_gate() {
  if ! gpu_idle_sample; then
    echo "GPU${PHYSICAL_GPU} is externally occupied; exiting resume-safely."
    exit 75
  fi
  sleep 31
  if ! gpu_idle_sample; then
    echo "GPU${PHYSICAL_GPU} failed the second idle sample; exiting resume-safely."
    exit 75
  fi
}

write_state() {
  local phase="$1" scene="$2"
  "$PYTHON" - "$STATE" "$phase" "$scene" "$CAL_ROOT" "${SCENES[@]}" <<'PY'
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

path = Path(sys.argv[1])
phase = sys.argv[2]
scene = sys.argv[3]
root = Path(sys.argv[4])
scenes = sys.argv[5:]
completed = [
    item for item in scenes
    if (root / item / "zplusm_scene_input.npz").is_file()
    and (root / item / "sim3_alignment.json").is_file()
]
payload = {
    "schema": "nav3r-zplusm-known-camera-17train-state/v1",
    "phase": phase,
    "pid": os.getppid(),
    "current_scene": scene,
    "completed_scene_ids": completed,
    "completed_count": len(completed),
    "expected_count": len(scenes),
    "updated_at": datetime.now(timezone.utc).isoformat(),
}
path.write_text(json.dumps(payload, indent=2) + "\n")
PY
}

mkdir -p "$CAL_ROOT"
write_state running ""
for SCENE_ID in "${SCENES[@]}"; do
  TARGET="$CAL_ROOT/$SCENE_ID"
  INDIVIDUAL="$ROOT/runtime/ptv3/status/zplusm_pointcloud_geometry_known_camera_rgb_scale_support2_005_dropfloor_32768_${SCENE_ID}.json"
  RGB_SCALE="$ROOT/runtime/ptv3/status/zplusm_rgb_depth_scale_${SCENE_ID}.json"
  if [[ -f "$TARGET/zplusm_scene_input.npz" && -f "$TARGET/sim3_alignment.json" && -f "$INDIVIDUAL" ]] \
    && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "passed")' "$INDIVIDUAL"; then
    echo "skip_passed scene=$SCENE_ID"
    continue
  fi
  SOURCE="$RAW_ROOT/$SCENE_ID"
  if [[ ! -f "$SOURCE/zplusm_scene_input.npz" || ! -f "$SOURCE/provenance.json" || ! -f "$SOURCE/sim3_alignment.json" ]]; then
    wait_for_clean_gpu_gate
    write_state reconstructing "$SCENE_ID"
    env \
      ZPLUSM_GEOMETRY_SCENE_ID="$SCENE_ID" \
      ZPLUSM_GEOMETRY_GPU="$PHYSICAL_GPU" \
      ZPLUSM_GEOMETRY_NAVR1_MAX_POINTS=2000000 \
      ZPLUSM_GEOMETRY_RUN_MODE=full \
      ZPLUSM_GEOMETRY_PRIOR_SOURCE=none \
      ZPLUSM_GEOMETRY_CONFIG_TAG="$RAW_TAG" \
      bash scripts/run_zplusm_geometry_fix_one_h800.sh
  fi

  write_state rgb_scale_calibration "$SCENE_ID"
  "$PYTHON" scripts/estimate_zplusm_rgb_depth_scales.py \
    --input-package "$SOURCE/zplusm_scene_input.npz" \
    --provenance "$SOURCE/provenance.json" \
    --alignment "$SOURCE/sim3_alignment.json" \
    --output "$RGB_SCALE"
  mkdir -p "$TARGET"
  cp "$SOURCE/provenance.json" "$TARGET/provenance.json"
  cp "$SOURCE/sim3_alignment.json" "$TARGET/source_sim3_alignment.json"
  "$PYTHON" scripts/calibrate_zplusm_scene_package.py \
    --input-package "$SOURCE/zplusm_scene_input.npz" \
    --provenance "$SOURCE/provenance.json" \
    --alignment "$SOURCE/sim3_alignment.json" \
    --rgb-scale-calibration "$RGB_SCALE" \
    --support-voxel-m 0.05 \
    --minimum-view-support 2 \
    --drop-confidence-floor \
    --output-package "$TARGET/zplusm_scene_input.npz" \
    --output-manifest "$TARGET/known_camera_calibration.json" \
    --output-alignment "$TARGET/sim3_alignment.json" \
    --max-points 32768
  if ! "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
    --reconstruction-root "$CAL_ROOT" \
    --processed-root runtime/ptv3/data/processed_hm3d_official_train \
    --scene-id "$SCENE_ID" \
    --output "$INDIVIDUAL"; then
    echo "scene_gate_failed scene=$SCENE_ID status=$INDIVIDUAL" >&2
    write_state failed "$SCENE_ID"
    exit 3
  fi
  write_state running "$SCENE_ID"
done

if ! "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
  --reconstruction-root "$CAL_ROOT" \
  --processed-root runtime/ptv3/data/processed_hm3d_official_train \
  --output "$FINAL"; then
  write_state failed aggregate
  exit 4
fi
write_state passed aggregate
