#!/usr/bin/env bash
set -euo pipefail

# Four-GPU, resume-safe expansion from one local window to full trajectories.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
MANIFEST="$ROOT/runtime/ptv3/alignment_manifest_17train_5val_final.json"
TAG="${ZPLUSM_MULTIWINDOW_BATCH_TAG:-stride4_v2}"
STATUS_ROOT="$ROOT/runtime/ptv3/status"
LOG_ROOT="$ROOT/runtime/ptv3/logs"
STATE="$STATUS_ROOT/zplusm_multiwindow_22scene_${TAG}.json"
LOCK="$STATUS_ROOT/zplusm_multiwindow_22scene_${TAG}.lock"
JOB_ROOT="$STATUS_ROOT/zplusm_multiwindow_jobs_${TAG}"
TRAIN_DATA="$ROOT/runtime/ptv3/data/processed_hm3d_official_train"
VAL_DATA="$ROOT/runtime/ptv3/data/processed_hm3d_validation"
TRAIN_OUTPUT="$ROOT/runtime/ptv3/reconstructed_hm3d_multiwindow_131072_17train/scans_train"
VAL_OUTPUT="$ROOT/runtime/ptv3/reconstructed_hm3d_multiwindow_131072_5val/scans_train"

cd "$ROOT"
mkdir -p "$STATUS_ROOT" "$LOG_ROOT" "$JOB_ROOT" "$TRAIN_OUTPUT" "$VAL_OUTPUT"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "multiwindow_22scene_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

write_state() {
  "$PYTHON" - "$STATE" "$1" "$TAG" <<'PY'
import json,os,sys
from datetime import datetime,timezone
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({
  "schema":"nav3r-zplusm-multiwindow-22scene-state/v1",
  "phase":sys.argv[2], "tag":sys.argv[3], "pid":os.getppid(),
  "updated_at":datetime.now(timezone.utc).isoformat(),
},indent=2)+"\n")
PY
}

write_state planning
"$PYTHON" - "$MANIFEST" "$JOB_ROOT/scenes.tsv" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
with open(sys.argv[2],"w") as f:
    for scene in d["validation_scene_ids"]:
        f.write(f"validation\t{scene}\n")
    for scene in d["selected_train_scene_ids"]:
        f.write(f"train\t{scene}\n")
PY

: >"$JOB_ROOT/all.tsv"
: >"$JOB_ROOT/fallback.tsv"
while IFS=$'\t' read -r split scene; do
  if [[ "$split" == "validation" ]]; then data_root="$VAL_DATA"; else data_root="$TRAIN_DATA"; fi
  plan="$STATUS_ROOT/zplusm_geometry_window_plan_${scene}_${TAG}.json"
  if ! "$PYTHON" scripts/plan_zplusm_geometry_windows.py \
    --scene-root "$data_root/scans_train/hm3d-$scene" --stride 4 --output "$plan" >/dev/null; then
    rm -f "$plan"
    printf '%s\t%s\n' "$split" "$scene" >>"$JOB_ROOT/fallback.tsv"
    echo "single_window_fallback_planned scene=$scene" >&2
    continue
  fi
  count="$($PYTHON -c 'import json,sys; print(json.load(open(sys.argv[1]))["window_count"])' "$plan")"
  for ((index=0; index<count; index++)); do
    printf '%s\t%s\t%s\t%s\t%s\n' "$split" "$scene" "$index" "$data_root" "$plan" >>"$JOB_ROOT/all.tsv"
  done
done <"$JOB_ROOT/scenes.tsv"

for gpu in 0 1 2 3; do : >"$JOB_ROOT/gpu${gpu}.tsv"; done
job_index=0
while IFS= read -r line; do
  gpu=$((job_index % 4))
  printf '%s\n' "$line" >>"$JOB_ROOT/gpu${gpu}.tsv"
  job_index=$((job_index + 1))
done <"$JOB_ROOT/all.tsv"

write_state reconstructing
worker() {
  local gpu="$1" split scene index data_root plan
  while IFS=$'\t' read -r split scene index data_root plan; do
    window_status="$STATUS_ROOT/zplusm_multiwindow_${scene}_${TAG}_$(printf '%03d' "$index").json"
    if [[ -s "$window_status" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") not in {"passed","failed"})' "$window_status"; then
      continue
    fi
    log="$LOG_ROOT/zplusm_multiwindow_${scene}_${TAG}_$(printf '%03d' "$index").log"
    if ! env ZPLUSM_MULTIWINDOW_SCENE_ID="$scene" \
      ZPLUSM_MULTIWINDOW_INDEX="$index" ZPLUSM_MULTIWINDOW_GPU="$gpu" \
      ZPLUSM_MULTIWINDOW_TAG="$TAG" ZPLUSM_MULTIWINDOW_PLAN="$plan" \
      ZPLUSM_MULTIWINDOW_DATA_ROOT="$data_root" \
      bash scripts/run_zplusm_multiwindow_one_h800.sh >"$log" 2>&1; then
      echo "window_gate_failed scene=$scene index=$index gpu=$gpu" >&2
    fi
  done <"$JOB_ROOT/gpu${gpu}.tsv"
}

worker 0 & p0=$!
worker 1 & p1=$!
worker 2 & p2=$!
worker 3 & p3=$!
wait "$p0" "$p1" "$p2" "$p3"

write_state finalizing
while IFS=$'\t' read -r split scene; do
  final_status="$STATUS_ROOT/zplusm_multiwindow_final_${scene}_${TAG}.json"
  if [[ -s "$final_status" ]] && "$PYTHON" -c 'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "passed")' "$final_status"; then
    echo "multiwindow_scene_already_finalized scene=$scene"
    continue
  fi
  if [[ "$split" == "validation" ]]; then
    data_root="$VAL_DATA"; output_root="$VAL_OUTPUT"
    fallback_root="$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train"
  else
    data_root="$TRAIN_DATA"; output_root="$TRAIN_OUTPUT"
    fallback_root="$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train"
  fi
  plan="$STATUS_ROOT/zplusm_geometry_window_plan_${scene}_${TAG}.json"
  if [[ ! -s "$plan" ]]; then
    mkdir -p "$output_root/$scene"
    cp -a "$fallback_root/$scene/." "$output_root/$scene/"
    geometry="$STATUS_ROOT/zplusm_multiwindow_final_${scene}_${TAG}_geometry.json"
    "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
      --reconstruction-root "$output_root" --processed-root "$data_root" \
      --scene-id "$scene" --output "$geometry"
    "$PYTHON" - "$final_status" "$scene" "$geometry" <<'PY'
import json,sys
from pathlib import Path
g=json.load(open(sys.argv[3]))
assert g["status"] == "passed"
Path(sys.argv[1]).write_text(json.dumps({
  "schema":"nav3r-zplusm-multiwindow-finalize/v1", "status":"passed",
  "scene_id":sys.argv[2], "mode":"verified_single_window_fallback",
  "fallback_reason":"no_two_position_contiguous_geometry_window",
  "geometry_status":sys.argv[3], "geometry_aggregate":g["aggregate"],
  "reference_depth_used_for_calibration":False,
  "point_level_registration_used":False,
},indent=2)+"\n")
PY
    continue
  fi
  "$PYTHON" scripts/finalize_zplusm_multiwindow_scene.py \
    --project-root "$ROOT" --scene-id "$scene" --tag "$TAG" --plan "$plan" \
    --processed-root "$data_root" --output-root "$output_root" --max-points 131072 \
    --status "$final_status"
done <"$JOB_ROOT/scenes.tsv"

write_state passed
echo "multiwindow_22scene_passed tag=$TAG jobs=$job_index"
