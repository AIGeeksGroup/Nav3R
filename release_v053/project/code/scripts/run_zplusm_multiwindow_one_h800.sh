#!/usr/bin/env bash
set -euo pipefail

# Reconstruct and depth-free calibrate exactly one preplanned geometry window.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
SCENE_ID="${ZPLUSM_MULTIWINDOW_SCENE_ID:?scene required}"
WINDOW_INDEX="${ZPLUSM_MULTIWINDOW_INDEX:?window index required}"
PHYSICAL_GPU="${ZPLUSM_MULTIWINDOW_GPU:?physical GPU required}"
WINDOW_TAG="${ZPLUSM_MULTIWINDOW_TAG:-base}"
MIN_RGB_SCALE="${ZPLUSM_MULTIWINDOW_MIN_RGB_SCALE:-0.90}"
MAX_RGB_SCALE="${ZPLUSM_MULTIWINDOW_MAX_RGB_SCALE:-1.10}"
DATA_ROOT="${ZPLUSM_MULTIWINDOW_DATA_ROOT:-$ROOT/runtime/ptv3/data/processed_hm3d_validation}"
PLAN="${ZPLUSM_MULTIWINDOW_PLAN:-$ROOT/runtime/ptv3/status/zplusm_geometry_window_plan_${SCENE_ID}.json}"
MANIFEST="$ROOT/runtime/ptv3/alignment_manifest_17train_5val_final.json"
RAW_BASE="$ROOT/runtime/ptv3/reconstructed_hm3d_multiwindow_raw/$SCENE_ID/$WINDOW_TAG/window_$(printf '%03d' "$WINDOW_INDEX")"
CAL_BASE="$ROOT/runtime/ptv3/reconstructed_hm3d_multiwindow_calibrated/$SCENE_ID/$WINDOW_TAG/window_$(printf '%03d' "$WINDOW_INDEX")"
RAW="$RAW_BASE/scans_train/$SCENE_ID"
CAL="$CAL_BASE/$SCENE_ID"
STATUS="$ROOT/runtime/ptv3/status/zplusm_multiwindow_${SCENE_ID}_${WINDOW_TAG}_$(printf '%03d' "$WINDOW_INDEX").json"
LOCK="$ROOT/runtime/ptv3/status/zplusm_multiwindow_${SCENE_ID}_${WINDOW_TAG}_$(printf '%03d' "$WINDOW_INDEX").lock"
RESERVATION="$ROOT/runtime/ptv3/status/zplusm_multiwindow_${SCENE_ID}_${WINDOW_TAG}_$(printf '%03d' "$WINDOW_INDEX")_gpu.json"

cd "$ROOT"
mkdir -p "$(dirname "$STATUS")" "$CAL"
if [[ -s "$STATUS" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "passed")' "$STATUS"; then
  echo "multiwindow_already_passed:$SCENE_ID:$WINDOW_INDEX"
  exit 0
fi
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "multiwindow_already_running:$SCENE_ID:$WINDOW_INDEX"
  exit 0
fi
trap 'rm -f "$RESERVATION"; rmdir "$LOCK" 2>/dev/null || true' EXIT

gpu_idle_once() {
  local processes memory utilization
  processes="$(nvidia-smi -i "$PHYSICAL_GPU" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)"
  [[ -z "${processes//[[:space:]]/}" ]] || return 1
  IFS=, read -r memory utilization < <(nvidia-smi -i "$PHYSICAL_GPU" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits)
  memory="${memory//[[:space:]]/}"; utilization="${utilization//[[:space:]]/}"
  [[ "$memory" -lt 1536 && "$utilization" -lt 5 ]]
}

while true; do
  if gpu_idle_once; then
    sleep 31
    if gpu_idle_once; then break; fi
  fi
  sleep 60
done
"$PYTHON" - "$RESERVATION" "$PHYSICAL_GPU" "$SCENE_ID" "$WINDOW_INDEX" <<'PY'
import json,os,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "physical_gpu": int(sys.argv[2]), "pid": os.getppid(),
    "purpose": "zplusm_multiwindow_reconstruction",
    "scene_id": sys.argv[3], "window_index": int(sys.argv[4]),
}, indent=2) + "\n")
PY
export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$ROOT/runtime/ptv3/hf_home"
export TORCH_HOME="$ROOT/runtime/ptv3/torch_home"

mapfile -t FRAME_INDICES < <(
  "$PYTHON" -c 'import json,sys; d=json.load(open(sys.argv[1])); print("\n".join(map(str,d["windows"][int(sys.argv[2])]["frame_indices"])))' "$PLAN" "$WINDOW_INDEX"
)
[[ "${#FRAME_INDICES[@]}" -ge 2 ]] || { echo "window_too_short"; exit 2; }
FRAME_ARGS=()
for index in "${FRAME_INDICES[@]}"; do FRAME_ARGS+=(--frame-index "$index"); done

if [[ ! -s "$RAW/zplusm_scene_input.npz" ]]; then
  "$PYTHON" scripts/precompute_zplusm_ptv3_hm3d_scene.py \
    --data-root "$DATA_ROOT" --split scans_train --scene-id "$SCENE_ID" \
    --max-frames "${#FRAME_INDICES[@]}" --navr1-max-points 2000000 \
    --run-mode full --prior-source none --frame-selection explicit \
    "${FRAME_ARGS[@]}" --output-root "$RAW_BASE" \
    --weights 20260723/model/model.safetensors \
    --alignment-manifest "$MANIFEST" \
    --mvsplat-checkpoint 20260723/dependencies/mvsplat/re10k.ckpt \
    --mvsplat-config 20260723/dependencies/mvsplat/costvolume_re10k.yaml
fi
if [[ ! -s "$RAW/sim3_alignment.json" ]]; then
  "$PYTHON" scripts/evaluate_zplusm_habitat_sim3_alignment.py \
    --scene-package "$RAW/zplusm_scene_input.npz" \
    --provenance "$RAW/provenance.json" \
    --output "$RAW/sim3_alignment.json" --max-rmse-m 0.25
fi

RGB_SCALE="$CAL/rgb_depth_scale.json"
"$PYTHON" scripts/estimate_zplusm_rgb_depth_scales.py \
  --input-package "$RAW/zplusm_scene_input.npz" \
  --provenance "$RAW/provenance.json" --alignment "$RAW/sim3_alignment.json" \
  --minimum-reliable-scene-scale "$MIN_RGB_SCALE" \
  --maximum-reliable-scene-scale "$MAX_RGB_SCALE" \
  --output "$RGB_SCALE"
cp "$RAW/provenance.json" "$CAL/provenance.json"
"$PYTHON" scripts/calibrate_zplusm_scene_package.py \
  --input-package "$RAW/zplusm_scene_input.npz" \
  --provenance "$RAW/provenance.json" --alignment "$RAW/sim3_alignment.json" \
  --rgb-scale-calibration "$RGB_SCALE" --support-voxel-m 0.05 \
  --minimum-view-support 2 --drop-confidence-floor \
  --output-package "$CAL/zplusm_scene_input.npz" \
  --output-manifest "$CAL/known_camera_calibration.json" \
  --output-alignment "$CAL/sim3_alignment.json" --max-points 32768
"$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
  --reconstruction-root "$CAL_BASE" --processed-root "$DATA_ROOT" \
  --scene-id "$SCENE_ID" --output "$STATUS"
echo "multiwindow_passed:$SCENE_ID:$WINDOW_INDEX:gpu$PHYSICAL_GPU"
