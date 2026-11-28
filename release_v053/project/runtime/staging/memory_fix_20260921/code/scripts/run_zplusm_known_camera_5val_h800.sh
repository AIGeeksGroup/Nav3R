#!/usr/bin/env bash
set -euo pipefail

# Build the five held-out validation reconstructions with exactly the same
# depth-free known-camera calibration and frozen geometry gates as 17-train.
# This is data preparation only; it never imports or launches fusion training.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
MANIFEST="$ROOT/runtime/ptv3/alignment_manifest_17train_5val_final.json"
GPU_CANDIDATES_TEXT="${ZPLUSM_GEOMETRY_GPU_CANDIDATES:-0 1 2 3 4 5 6 7}"
read -r -a GPU_CANDIDATES <<< "$GPU_CANDIDATES_TEXT"
PHYSICAL_GPU=""
SOURCE_KEY="${NAV3R_SOURCE_KEY:-/home/ubuntu/.ssh/nav3r_migration_ed25519}"
SOURCE_HOST="${NAV3R_SOURCE_HOST:-60.171.65.125}"
SOURCE_PORT="${NAV3R_SOURCE_PORT:-30116}"
SOURCE_BASE="${NAV3R_SOURCE_BASE:-${ROOT}/runtime/ptv3/data/processed_hm3d_source/scans_train}"
DATA_ROOT="$ROOT/runtime/ptv3/data/processed_hm3d_validation"
RAW_TAG="full_rgb_2000000_5val_geometry_path"
RAW_ROOT="$ROOT/runtime/ptv3/reconstructed_hm3d_coverage_fix_${RAW_TAG}/scans_train"
CAL_ROOT="$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train"
STATE="$ROOT/runtime/ptv3/status/zplusm_known_camera_5val_batch.json"
FINAL="$ROOT/runtime/ptv3/status/zplusm_pointcloud_geometry_known_camera_rgb_scale_support2_005_dropfloor_5val.json"
LOCK="$ROOT/runtime/ptv3/status/zplusm_known_camera_5val.lock"
GPU_RESERVATION="$ROOT/runtime/ptv3/status/zplusm_known_camera_5val_gpu_reservation.json"
MIGRATION_MARKER="$DATA_ROOT/.five_validation_scenes_rsync_complete"

cd "$ROOT"
mkdir -p "$(dirname "$STATE")" "$DATA_ROOT/scans_train" "$RAW_ROOT" "$CAL_ROOT"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "zplusm_known_camera_5val_already_running"
  exit 0
fi
trap 'rm -f "$GPU_RESERVATION" 2>/dev/null || true; rmdir "$LOCK" 2>/dev/null || true' EXIT

mapfile -t SCENES < <(
  "$PYTHON" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["validation_scene_ids"]))' "$MANIFEST"
)
[[ "${#SCENES[@]}" -eq 5 ]] || { echo "Expected five validation scenes" >&2; exit 2; }

write_state() {
  local phase="$1" scene="$2"
  "$PYTHON" - "$STATE" "$phase" "$scene" "$CAL_ROOT" "${SCENES[@]}" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
path, phase, scene, root = Path(sys.argv[1]), sys.argv[2], sys.argv[3], Path(sys.argv[4])
scenes = sys.argv[5:]
complete = [s for s in scenes if (root/s/"zplusm_scene_input.npz").is_file() and (root/s/"fixed_reference.json").is_file()]
path.write_text(json.dumps({
    "schema": "nav3r-zplusm-known-camera-5val-state/v1",
    "phase": phase,
    "pid": os.getppid(),
    "current_scene": scene,
    "completed_scene_ids": complete,
    "completed_count": len(complete),
    "expected_count": len(scenes),
    "training_started": False,
    "updated_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
}

gpu_idle_sample() {
  local gpu="$1"
  local processes memory utilization
  processes="$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits 2>/dev/null || true)"
  [[ -z "${processes//[[:space:]]/}" ]] || return 1
  IFS=, read -r memory utilization < <(
    nvidia-smi -i "$gpu" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits
  )
  memory="${memory//[[:space:]]/}"
  utilization="${utilization//[[:space:]]/}"
  [[ "$memory" -lt 1536 && "$utilization" -lt 5 ]]
}

wait_for_clean_gpu_gate() {
  local gpu
  local -a first_pass=()
  while true; do
    first_pass=()
    for gpu in "${GPU_CANDIDATES[@]}"; do
      if gpu_idle_sample "$gpu"; then
        first_pass+=("$gpu")
      fi
    done
    if [[ "${#first_pass[@]}" -eq 0 ]]; then
      echo "No clean GPU among candidates: ${GPU_CANDIDATES[*]}; waiting 60s" >&2
      sleep 60
      continue
    fi
    sleep 31
    for gpu in "${first_pass[@]}"; do
      if gpu_idle_sample "$gpu"; then
        PHYSICAL_GPU="$gpu"
        export CUDA_VISIBLE_DEVICES="$PHYSICAL_GPU"
        "$PYTHON" - "$GPU_RESERVATION" "$PHYSICAL_GPU" <<'PY'
import json, os, sys
from datetime import datetime, timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
    "schema": "nav3r-gpu-reservation/v1",
    "physical_gpu": int(sys.argv[2]),
    "pid": os.getppid(),
    "purpose": "zplusm_known_camera_5val_reconstruction",
    "created_at": datetime.now(timezone.utc).isoformat(),
}, indent=2) + "\n")
PY
        echo "Selected clean physical GPU${PHYSICAL_GPU} after two idle samples"
        return 0
      fi
    done
    echo "All first-pass GPU candidates became occupied; retrying" >&2
  done
}

write_state migrating_validation_rgbd ""
if [[ "${ZPLUSM_VALIDATION_DATA_MIGRATED:-0}" == "1" && ! -s "$MIGRATION_MARKER" ]]; then
  printf 'completed_at=%s\nscenes=%s\nsource=verified_prior_guard_run\n' \
    "$(date -u +%FT%TZ)" "${SCENES[*]}" > "$MIGRATION_MARKER"
fi
if [[ ! -s "$MIGRATION_MARKER" ]]; then
  for scene in "${SCENES[@]}"; do
    target="$DATA_ROOT/scans_train/hm3d-$scene"
    mkdir -p "$target"
    rsync -a --partial \
      -e "ssh -i $SOURCE_KEY -p $SOURCE_PORT -o BatchMode=yes" \
      "root@${SOURCE_HOST}:${SOURCE_BASE}/hm3d-${scene}/" "$target/"
  done
  printf 'completed_at=%s\nscenes=%s\n' "$(date -u +%FT%TZ)" "${SCENES[*]}" > "$MIGRATION_MARKER"
fi

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export HF_HOME="$ROOT/runtime/ptv3/hf_home"
export TORCH_HOME="$ROOT/runtime/ptv3/torch_home"

for scene in "${SCENES[@]}"; do
  target="$CAL_ROOT/$scene"
  individual="$ROOT/runtime/ptv3/status/zplusm_pointcloud_geometry_known_camera_rgb_scale_support2_005_dropfloor_32768_${scene}.json"
  rgb_scale="$ROOT/runtime/ptv3/status/zplusm_rgb_depth_scale_${scene}.json"
  if [[ -s "$target/zplusm_scene_input.npz" && -s "$target/fixed_reference.json" && -s "$individual" ]] \
    && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "passed")' "$individual"; then
    echo "skip_passed scene=$scene"
    continue
  fi
  source="$RAW_ROOT/$scene"
  if [[ ! -s "$source/zplusm_scene_input.npz" || ! -s "$source/provenance.json" || ! -s "$source/sim3_alignment.json" ]]; then
    write_state waiting_for_gpu "$scene"
    wait_for_clean_gpu_gate
    write_state reconstructing "$scene"
    "$PYTHON" scripts/precompute_zplusm_ptv3_hm3d_scene.py \
      --data-root "$DATA_ROOT" \
      --split scans_train \
      --scene-id "$scene" \
      --max-frames 8 \
      --navr1-max-points 2000000 \
      --run-mode full \
      --prior-source none \
      --frame-selection geometry_path \
      --output-root "$(dirname "$RAW_ROOT")" \
      --weights 20260723/model/model.safetensors \
      --alignment-manifest "$MANIFEST" \
      --mvsplat-checkpoint 20260723/dependencies/mvsplat/re10k.ckpt \
      --mvsplat-config 20260723/dependencies/mvsplat/costvolume_re10k.yaml
    rm -f "$GPU_RESERVATION"
    "$PYTHON" scripts/evaluate_zplusm_habitat_sim3_alignment.py \
      --scene-package "$source/zplusm_scene_input.npz" \
      --provenance "$source/provenance.json" \
      --output "$source/sim3_alignment.json" \
      --max-rmse-m 0.25
  fi

  write_state calibrating "$scene"
  "$PYTHON" scripts/estimate_zplusm_rgb_depth_scales.py \
    --input-package "$source/zplusm_scene_input.npz" \
    --provenance "$source/provenance.json" \
    --alignment "$source/sim3_alignment.json" \
    --output "$rgb_scale"
  mkdir -p "$target"
  cp "$source/provenance.json" "$target/provenance.json"
  cp "$source/sim3_alignment.json" "$target/source_sim3_alignment.json"
  "$PYTHON" scripts/calibrate_zplusm_scene_package.py \
    --input-package "$source/zplusm_scene_input.npz" \
    --provenance "$source/provenance.json" \
    --alignment "$source/sim3_alignment.json" \
    --rgb-scale-calibration "$rgb_scale" \
    --support-voxel-m 0.05 \
    --minimum-view-support 2 \
    --drop-confidence-floor \
    --output-package "$target/zplusm_scene_input.npz" \
    --output-manifest "$target/known_camera_calibration.json" \
    --output-alignment "$target/sim3_alignment.json" \
    --max-points 32768
  if ! "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
    --reconstruction-root "$CAL_ROOT" \
    --processed-root "$DATA_ROOT" \
    --scene-id "$scene" \
    --output "$individual"; then
    write_state failed "$scene"
    exit 3
  fi
  "$PYTHON" scripts/select_ptv3_fixed_reference_camera.py \
    --scene-package "$target/zplusm_scene_input.npz" \
    --alignment "$target/sim3_alignment.json" \
    --provenance "$target/provenance.json" \
    --output "$target/fixed_reference.json" >/dev/null
  write_state running "$scene"
done

if ! "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
  --reconstruction-root "$CAL_ROOT" \
  --processed-root "$DATA_ROOT" \
  --output "$FINAL"; then
  write_state failed aggregate
  exit 4
fi
write_state passed aggregate
bash scripts/finalize_ptv3_corrected_reconstruction_interfaces_h800.sh
