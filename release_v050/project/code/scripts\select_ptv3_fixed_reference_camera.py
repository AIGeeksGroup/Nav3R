#!/usr/bin/env python3
"""Select one leakage-safe fixed camera for scene-level PTv3/MTU3D training."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav3r.integration.sonata_bridge import select_fixed_reference_camera
from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-package", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--canonical-reference",
        type=Path,
        default=None,
        help=(
            "Reuse this already-verified reference camera instead of selecting "
            "a new camera from the expanded package. This keeps the MTU3D "
            "baseline coordinate frame invariant across point-cloud ablations."
        ),
    )
    parser.add_argument(
        "--max-points",
        type=int,
        default=32768,
        help="Maximum trusted PTv3 input voxels retained for the scene.",
    )
    args = parser.parse_args()

    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    camera_files = [Path(path) for path in provenance["selected_camera_files"]]
    with np.load(args.scene_package, allow_pickle=False) as package_file:
        package = {key: package_file[key] for key in package_file.files}
    if camera_files and all(path.is_file() for path in camera_files):
        camera_poses = []
        for camera_file in camera_files:
            with np.load(camera_file, allow_pickle=False) as camera:
                camera_poses.append(np.asarray(camera["pose"], dtype=np.float32))
        camera_pose_source = "provenance_camera_files"
    else:
        # Migrated calibrated packages intentionally do not carry the original
        # RGB-D frame tree. Their poses_c2w were copied from those known Habitat
        # navigation cameras by calibrate_zplusm_scene_package.py. Only trust
        # this fallback when the adjacent manifest proves that provenance.
        calibration_path = args.scene_package.parent / "known_camera_calibration.json"
        if not calibration_path.is_file():
            missing = [str(path) for path in camera_files if not path.is_file()]
            raise FileNotFoundError(
                "Camera files are unavailable and no known-camera calibration "
                f"manifest exists; missing={missing[:4]}"
            )
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        if (
            calibration.get("reference_depth_used") is not False
            or not calibration.get("known_camera_poses_used")
        ):
            raise ValueError("Package camera-pose fallback lacks depth-free provenance")
        camera_poses = [
            np.asarray(pose, dtype=np.float32)
            for pose in np.asarray(package["poses_c2w"], dtype=np.float32)
        ]
        camera_pose_source = "calibrated_package_known_navigation_poses"
    if len(camera_poses) != len(provenance["selected_frame_names"]):
        raise ValueError("Camera pose count does not match selected frame provenance")
    if args.max_points < 128:
        raise ValueError("--max-points must be at least 128")
    canonical = None
    if args.canonical_reference is not None:
        canonical_bytes = args.canonical_reference.read_bytes()
        canonical = json.loads(canonical_bytes)
        canonical_pose = np.asarray(
            canonical["reference_camera_c2w_opengl"], dtype=np.float32
        )
        if canonical_pose.shape != (4, 4) or not np.isfinite(canonical_pose).all():
            raise ValueError("Canonical reference camera must be a finite 4x4 pose")
        camera_poses = [canonical_pose]
        camera_pose_source = "canonical_verified_reference"
    selection = select_fixed_reference_camera(
        package,
        sim3_reconstruction_to_habitat=np.asarray(alignment["sim3_matrix"]),
        camera_poses_c2w_opengl=camera_poses,
        config=replace(
            PTV3PreprocessConfig(grid_size_m=0.02),
            max_points=args.max_points,
        ),
        grid_size_candidates_m=(0.02, 0.01, 0.005),
    )
    selected_index = selection["selected_index"]
    result = {
        "schema": "nav3r-ptv3-fixed-reference/v1",
        "scene_id": provenance["scene_id"],
        "coordinate_frame": "habitat_world_xyz_y_up_opengl_camera",
        "selected_camera_index": selected_index,
        "selected_camera_file": (
            str(camera_files[selected_index])
            if camera_pose_source == "provenance_camera_files"
            else None
        ),
        "camera_pose_source": camera_pose_source,
        "reference_camera_c2w_opengl": selection[
            "selected_pose_c2w_opengl"
        ].astype(float).tolist(),
        "trusted_voxels": selection["trusted_voxels"],
        "minimum_trusted_voxels": selection["minimum_trusted_voxels"],
        "meets_minimum_trusted_voxels": selection[
            "meets_minimum_trusted_voxels"
        ],
        "selection_rule": selection["selection_rule"],
        "preprocess_config": selection["preprocess_config"],
        "candidates": selection["candidates"],
        "grid_trials": selection["grid_trials"],
        "quality_claim_allowed": False,
    }
    if canonical is not None:
        result.update(
            {
                "canonical_reference_reused": True,
                "canonical_reference_path": str(args.canonical_reference.resolve()),
                "canonical_reference_sha256": hashlib.sha256(
                    canonical_bytes
                ).hexdigest(),
                "canonical_reference_scene_id": canonical.get("scene_id"),
                "selection_rule": (
                    "fixed_canonical_verified_reference_then_frozen_preprocess_gate"
                ),
            }
        )
    else:
        result["canonical_reference_reused"] = False
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result["meets_minimum_trusted_voxels"]:
        raise SystemExit(
            f"Best reference has {result['trusted_voxels']} trusted voxels; "
            f"at least {result['minimum_trusted_voxels']} are required"
        )


if __name__ == "__main__":
    main()
