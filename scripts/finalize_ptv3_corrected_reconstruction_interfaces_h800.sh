#!/usr/bin/env bash
set -euo pipefail

# CPU-only preflight between geometry-verified zplusm packages and the frozen
# Sonata/MTU3D cache path. This script never starts training.
ROOT="${NAV3R_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PYTHON="${PTV3_PYTHON:-$ROOT/runtime/ptv3/conda_env/bin/python}"
MANIFEST="${PTV3_FINAL_MANIFEST:-$ROOT/runtime/ptv3/alignment_manifest_17train_5val_final.json}"
TRAIN_ROOT="${PTV3_TRAIN_RECON_ROOT:-$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_17train/scans_train}"
VAL_ROOT="${PTV3_VALIDATION_RECON_ROOT:-$ROOT/runtime/ptv3/reconstructed_hm3d_known_camera_rgb_scale_support2_005_dropfloor_32768_5val/scans_train}"
STATUS="${PTV3_INTERFACE_PREFLIGHT_STATUS:-$ROOT/runtime/ptv3/status/ptv3_corrected_interface_preflight.json}"

cd "$ROOT"
export PYTHONPATH="$ROOT:$ROOT/runtime/ptv3/sonata${PYTHONPATH:+:$PYTHONPATH}"
mapfile -t TRAIN_SCENES < <(
  "$PYTHON" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["selected_train_scene_ids"]))' "$MANIFEST"
)
mapfile -t VAL_SCENES < <(
  "$PYTHON" -c 'import json,sys; print("\n".join(json.load(open(sys.argv[1]))["validation_scene_ids"]))' "$MANIFEST"
)
[[ "${#TRAIN_SCENES[@]}" -eq 17 ]]
[[ "${#VAL_SCENES[@]}" -eq 5 ]]

for scene in "${TRAIN_SCENES[@]}"; do
  root="$TRAIN_ROOT/$scene"
  for file in zplusm_scene_input.npz provenance.json sim3_alignment.json known_camera_calibration.json; do
    [[ -s "$root/$file" ]] || { echo "missing_train_interface:$scene/$file" >&2; exit 2; }
  done
  if [[ ! -s "$root/fixed_reference.json" ]]; then
    "$PYTHON" scripts/select_ptv3_fixed_reference_camera.py \
      --scene-package "$root/zplusm_scene_input.npz" \
      --alignment "$root/sim3_alignment.json" \
      --provenance "$root/provenance.json" \
      --output "$root/fixed_reference.json" >/dev/null
  fi
done

"$PYTHON" - "$MANIFEST" "$TRAIN_ROOT" "$VAL_ROOT" "$STATUS" <<'PY'
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

manifest_path, train_root, val_root, status_path = map(Path, sys.argv[1:5])
manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def audit(scene_id, role, root):
    scene = root / scene_id
    required = (
        "zplusm_scene_input.npz",
        "provenance.json",
        "sim3_alignment.json",
        "known_camera_calibration.json",
        "fixed_reference.json",
    )
    missing = [name for name in required if not (scene / name).is_file()]
    item = {"scene_id": scene_id, "role": role, "root": str(scene), "missing": missing}
    if missing:
        item["status"] = "missing_corrected_interface"
        return item
    calibration = json.loads((scene / "known_camera_calibration.json").read_text())
    alignment = json.loads((scene / "sim3_alignment.json").read_text())
    reference = json.loads((scene / "fixed_reference.json").read_text())
    canonical_path_value = reference.get("canonical_reference_path")
    canonical_path = Path(canonical_path_value) if canonical_path_value else None
    canonical_reference_valid = False
    if (
        reference.get("camera_pose_source") == "canonical_verified_reference"
        and reference.get("canonical_reference_reused") is True
        and canonical_path is not None
        and canonical_path.is_file()
    ):
        canonical = json.loads(canonical_path.read_text())
        canonical_reference_valid = (
            reference.get("canonical_reference_sha256") == sha(canonical_path)
            and np.array_equal(
                np.asarray(reference["reference_camera_c2w_opengl"]),
                np.asarray(canonical["reference_camera_c2w_opengl"]),
            )
        )
    checks = {
        "reference_depth_not_used": calibration.get("reference_depth_used") is False,
        "point_level_registration_not_used": calibration.get("point_level_registration_used") is False,
        "known_camera_intrinsics_used": calibration.get("known_camera_intrinsics_used") is True,
        "known_camera_poses_used": calibration.get("known_camera_poses_used") is True,
        "identity_habitat_alignment": alignment.get("source_frame") == "habitat_world_xyz_y_up" and alignment.get("target_frame") == "habitat_world_xyz_y_up" and abs(float(alignment.get("scale", 0.0)) - 1.0) <= 1e-8,
        "fixed_reference_passed": reference.get("meets_minimum_trusted_voxels") is True,
        "fixed_reference_uses_known_pose": (
            reference.get("camera_pose_source") in {
                "provenance_camera_files",
                "calibrated_package_known_navigation_poses",
            }
            or canonical_reference_valid
        ),
        "canonical_reference_valid_if_used": (
            reference.get("camera_pose_source") != "canonical_verified_reference"
            or canonical_reference_valid
        ),
        "minimum_128_voxels": int(reference.get("trusted_voxels", 0)) >= 128,
    }
    item.update({
        "status": "ready" if all(checks.values()) else "failed_contract",
        "checks": checks,
        "package_sha256": sha(scene / "zplusm_scene_input.npz"),
        "alignment_sha256": sha(scene / "sim3_alignment.json"),
        "reference_sha256": sha(scene / "fixed_reference.json"),
        "trusted_voxels": int(reference.get("trusted_voxels", 0)),
        "grid_size_m": reference.get("preprocess_config", {}).get("grid_size_m"),
    })
    return item

train = [audit(s, "train", train_root) for s in manifest["selected_train_scene_ids"]]
validation = [audit(s, "validation", val_root) for s in manifest["validation_scene_ids"]]
train_ready = sum(item["status"] == "ready" for item in train)
val_ready = sum(item["status"] == "ready" for item in validation)
payload = {
    "schema": "nav3r-ptv3-corrected-interface-preflight/v1",
    "status": "ready" if train_ready == 17 and val_ready == 5 else "blocked",
    "training_allowed": train_ready == 17 and val_ready == 5,
    "training_started": False,
    "blocker": None if val_ready == 5 else "corrected_known-camera_validation_reconstructions_missing",
    "manifest": str(manifest_path),
    "manifest_sha256": sha(manifest_path),
    "train_root": str(train_root),
    "validation_root": str(val_root),
    "train_ready_count": train_ready,
    "validation_ready_count": val_ready,
    "train": train,
    "validation": validation,
}
status_path.parent.mkdir(parents=True, exist_ok=True)
status_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
print(json.dumps({k: payload[k] for k in ("status", "training_allowed", "blocker", "train_ready_count", "validation_ready_count")}, indent=2))
raise SystemExit(0 if payload["status"] == "ready" else 3)
PY
