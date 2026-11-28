#!/usr/bin/env bash
set -euo pipefail

# Re-finalize the already geometry-gated multi-window packages while preserving
# the original corrected navigation reference camera.  This is CPU/data work:
# it does not rerun zplusm, Sonata, MTU3D, or any GPU training.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
RUNTIME="$ROOT/runtime/ptv3"
STATUS_ROOT="$RUNTIME/status"
TAG="${ZPLUSM_MULTIWINDOW_BATCH_TAG:-stride4_v2}"
MANIFEST="$RUNTIME/alignment_manifest_17train_5val_final.json"
LOCK="$STATUS_ROOT/zplusm_multiwindow_canonicalref_${TAG}.lock"
STATE="$STATUS_ROOT/zplusm_multiwindow_canonicalref_${TAG}.json"
JOB_ROOT="$STATUS_ROOT/zplusm_multiwindow_canonicalref_jobs_${TAG}"
TRAIN_DATA="$RUNTIME/data/processed_hm3d_official_train"
VAL_DATA="$RUNTIME/data/processed_hm3d_validation"
TRAIN_OUTPUT="$RUNTIME/reconstructed_hm3d_multiwindow_131072_canonicalref_17train/scans_train"
VAL_OUTPUT="$RUNTIME/reconstructed_hm3d_multiwindow_131072_canonicalref_5val/scans_train"

cd "$ROOT"
mkdir -p "$STATUS_ROOT" "$JOB_ROOT" "$TRAIN_OUTPUT" "$VAL_OUTPUT"
if ! mkdir "$LOCK" 2>/dev/null; then
  echo "multiwindow_canonical_reference_fix_already_running"
  exit 0
fi
trap 'rmdir "$LOCK" 2>/dev/null || true' EXIT

"$PYTHON" - "$MANIFEST" "$JOB_ROOT/scenes.tsv" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
with open(sys.argv[2],"w") as f:
    for scene in d["validation_scene_ids"]:
        f.write(f"validation\t{scene}\n")
    for scene in d["selected_train_scene_ids"]:
        f.write(f"train\t{scene}\n")
PY

for worker in 0 1 2 3; do : >"$JOB_ROOT/worker${worker}.tsv"; done
index=0
while IFS= read -r line; do
  printf '%s\n' "$line" >>"$JOB_ROOT/worker$((index % 4)).tsv"
  index=$((index + 1))
done <"$JOB_ROOT/scenes.tsv"

worker() {
  local worker_index="$1" split scene data_root output_root source_root canonical_root plan final_status geometry
  while IFS=$'\t' read -r split scene; do
    if [[ "$split" == "validation" ]]; then
      data_root="$VAL_DATA"; output_root="$VAL_OUTPUT"
      source_root="$RUNTIME/reconstructed_hm3d_multiwindow_131072_5val/scans_train"
      canonical_root="$RUNTIME/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train"
    else
      data_root="$TRAIN_DATA"; output_root="$TRAIN_OUTPUT"
      source_root="$RUNTIME/reconstructed_hm3d_multiwindow_131072_17train/scans_train"
      canonical_root="$RUNTIME/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train"
    fi
    plan="$STATUS_ROOT/zplusm_geometry_window_plan_${scene}_${TAG}.json"
    final_status="$STATUS_ROOT/zplusm_multiwindow_canonicalref_final_${scene}_${TAG}.json"
    if [[ -s "$final_status" ]] && "$PYTHON" -c \
      'import json,sys; raise SystemExit(json.load(open(sys.argv[1])).get("status") != "passed")' \
      "$final_status"; then
      continue
    fi
    if [[ ! -s "$plan" ]]; then
      # The original geometry-only planner may intentionally reject a short
      # trajectory with fewer than three distinct camera positions. Preserve
      # its already-verified single-window output, but still regenerate the
      # reference manifest with explicit canonical-frame provenance.
      mkdir -p "$output_root/$scene"
      cp -a "$source_root/$scene/." "$output_root/$scene/"
      "$PYTHON" scripts/select_ptv3_fixed_reference_camera.py \
        --scene-package "$output_root/$scene/zplusm_scene_input.npz" \
        --alignment "$output_root/$scene/sim3_alignment.json" \
        --provenance "$output_root/$scene/provenance.json" \
        --canonical-reference "$canonical_root/$scene/fixed_reference.json" \
        --max-points 131072 --output "$output_root/$scene/fixed_reference.json"
      geometry="${final_status%.json}_geometry.json"
      "$PYTHON" scripts/evaluate_zplusm_pointcloud_geometry.py \
        --reconstruction-root "$output_root" --processed-root "$data_root" \
        --scene-id "$scene" --output "$geometry"
      "$PYTHON" - "$final_status" "$scene" "$geometry" <<'PY'
import json,sys
from pathlib import Path
g=json.load(open(sys.argv[3])); assert g["status"] == "passed"
Path(sys.argv[1]).write_text(json.dumps({
  "schema":"nav3r-zplusm-multiwindow-finalize/v1","status":"passed",
  "scene_id":sys.argv[2],"mode":"verified_short_trajectory_fallback",
  "geometry_status":sys.argv[3],"geometry_aggregate":g["aggregate"],
  "reference_depth_used_for_calibration":False,
  "point_level_registration_used":False,
  "canonical_navigation_reference_reused":True,
},indent=2)+"\n")
PY
      continue
    fi
    "$PYTHON" scripts/finalize_zplusm_multiwindow_scene.py \
      --project-root "$ROOT" --scene-id "$scene" --tag "$TAG" --plan "$plan" \
      --processed-root "$data_root" --output-root "$output_root" \
      --max-points 131072 --status "$final_status"
  done <"$JOB_ROOT/worker${worker_index}.tsv"
}

worker 0 & p0=$!
worker 1 & p1=$!
worker 2 & p2=$!
worker 3 & p3=$!
wait "$p0" "$p1" "$p2" "$p3"

"$PYTHON" - "$MANIFEST" "$TRAIN_OUTPUT" "$VAL_OUTPUT" "$STATE" <<'PY'
import hashlib,json,sys
from pathlib import Path
import numpy as np

manifest=json.load(open(sys.argv[1]))
train_root,val_root,state=map(Path,sys.argv[2:])
ptv3=train_root.parents[1]
old_train=ptv3 / "reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train"
old_val=ptv3 / "reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train"
rows=[]
for split,scenes,new_root,old_root in (
    ("train",manifest["selected_train_scene_ids"],train_root,old_train),
    ("validation",manifest["validation_scene_ids"],val_root,old_val),
):
    for scene in scenes:
        new_path=new_root/scene/"fixed_reference.json"
        old_path=old_root/scene/"fixed_reference.json"
        new=json.load(open(new_path)); old=json.load(open(old_path))
        pose_error=float(np.max(np.abs(
            np.asarray(new["reference_camera_c2w_opengl"],dtype=float)-
            np.asarray(old["reference_camera_c2w_opengl"],dtype=float)
        )))
        rows.append({
            "split":split,"scene_id":scene,"pose_max_abs_error":pose_error,
            "trusted_voxels":new["trusted_voxels"],
            "canonical_reference_reused":new.get("canonical_reference_reused"),
            "fixed_reference_sha256":hashlib.sha256(new_path.read_bytes()).hexdigest(),
        })
gates={
    "scene_count_22":len(rows)==22,
    "all_reference_poses_bitwise_equal":all(r["pose_max_abs_error"]==0 for r in rows),
    "all_canonical_reference_reused":all(r["canonical_reference_reused"] is True for r in rows),
    "all_have_at_least_128_trusted_voxels":all(r["trusted_voxels"]>=128 for r in rows),
}
payload={
    "schema":"nav3r-ptv3-multiwindow-canonical-reference/v1",
    "status":"passed" if all(gates.values()) else "failed",
    "gates":gates,"scenes":rows,
    "train_root":str(train_root),"validation_root":str(val_root),
    "baseline_coordinate_frame_changed":False,
}
state.write_text(json.dumps(payload,indent=2)+"\n")
print(json.dumps(payload))
if payload["status"] != "passed": raise SystemExit(3)
PY

echo "multiwindow_canonical_reference_fix_passed"
