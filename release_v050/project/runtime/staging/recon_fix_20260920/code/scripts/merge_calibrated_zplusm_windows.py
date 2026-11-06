#!/usr/bin/env python3
"""Merge depth-free known-camera zplusm windows into one scene cloud."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav3r.integration.zplusm_calibration import select_spatial_coverage_points


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--window-dir", type=Path, action="append", required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-points", type=int, default=131072)
    args = parser.parse_args()
    if args.max_points < 32768:
        raise ValueError("Multi-window output must retain at least 32768 points")

    point_parts = []
    color_parts = []
    confidence_parts = []
    view_parts = []
    pose_parts = []
    intrinsic_parts = []
    frame_names = []
    camera_files = []
    window_records = []
    next_view_id = 0
    scene_id = None
    source_scene_root = None
    alignment_rmses = []
    for window_index, window_dir in enumerate(args.window_dir):
        package_path = window_dir / "zplusm_scene_input.npz"
        provenance_path = window_dir / "provenance.json"
        calibration_path = window_dir / "known_camera_calibration.json"
        alignment_path = window_dir / "sim3_alignment.json"
        provenance = json.loads(provenance_path.read_text())
        calibration = json.loads(calibration_path.read_text())
        alignment = json.loads(alignment_path.read_text())
        if calibration.get("reference_depth_used") is not False:
            raise ValueError(f"Window {window_dir} is not depth-free")
        if not calibration.get("known_camera_poses_used"):
            raise ValueError(f"Window {window_dir} lacks known-camera provenance")
        if alignment.get("source_frame") != "habitat_world_xyz_y_up":
            raise ValueError(f"Window {window_dir} is not in Habitat world frame")
        current_scene = provenance["scene_id"]
        if scene_id is None:
            scene_id = current_scene
            source_scene_root = provenance["source_scene_root"]
        if current_scene != scene_id:
            raise ValueError("Cannot merge windows from different scenes")
        with np.load(package_path, allow_pickle=False) as package:
            points = np.asarray(package["point_cloud_world"], dtype=np.float32)
            colors = np.asarray(package["point_colors_uint8"], dtype=np.uint8)
            confidence = np.asarray(package["point_confidence"], dtype=np.float32)
            views = np.asarray(package["point_view_ids"], dtype=np.int64)
            poses = np.asarray(package["poses_c2w"], dtype=np.float32)
            intrinsics = np.asarray(package["intrinsics"], dtype=np.float32)
        if points.shape != colors.shape or points.shape[:-1] != confidence.shape:
            raise ValueError(f"Point payload shape mismatch in {window_dir}")
        if views.shape != confidence.shape:
            raise ValueError(f"View ID shape mismatch in {window_dir}")
        unique_views = sorted(np.unique(views).tolist())
        remap = {old: next_view_id + index for index, old in enumerate(unique_views)}
        remapped_views = np.asarray([remap[int(item)] for item in views], dtype=np.int32)
        next_view_id += len(unique_views)
        point_parts.append(points)
        color_parts.append(colors)
        confidence_parts.append(confidence)
        view_parts.append(remapped_views)
        pose_parts.append(poses)
        intrinsic_parts.append(intrinsics)
        frame_names.extend(provenance["selected_frame_names"])
        camera_files.extend(provenance["selected_camera_files"])
        alignment_rmses.append(float(alignment["rmse_m"]))
        window_records.append(
            {
                "window_index": window_index,
                "path": str(window_dir.resolve()),
                "frame_names": provenance["selected_frame_names"],
                "input_points": int(len(points)),
                "camera_alignment_rmse_m": float(alignment["rmse_m"]),
            }
        )

    points = np.concatenate(point_parts, axis=0)
    colors = np.concatenate(color_parts, axis=0)
    confidence = np.concatenate(confidence_parts, axis=0)
    view_ids = np.concatenate(view_parts, axis=0)
    selected = select_spatial_coverage_points(
        points, confidence, args.max_points, initial_voxel_m=0.03
    )
    points = points[selected]
    colors = colors[selected]
    confidence = confidence[selected]
    view_ids = view_ids[selected]
    center = np.median(points, axis=0).astype(np.float32)
    radii = np.linalg.norm(points - center, axis=1)
    scale = float(np.percentile(radii, 95.0))

    args.output_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output_dir / "zplusm_scene_input.npz",
        point_cloud_world=points.astype(np.float32),
        point_cloud_normalized=((points - center) / max(scale, 1e-6)).astype(
            np.float32
        ),
        point_colors_uint8=colors.astype(np.uint8),
        point_confidence=confidence.astype(np.float32),
        point_center=center,
        point_scale=np.asarray([scale], dtype=np.float32),
        point_view_ids=view_ids.astype(np.int32),
        poses_c2w=np.concatenate(pose_parts, axis=0).astype(np.float32),
        intrinsics=np.concatenate(intrinsic_parts, axis=0).astype(np.float32),
    )
    provenance = {
        "schema": "nav3r-zplusm-multiwindow-source/v1",
        "purpose": "frozen_ptv3_mtu3d_adapter_scene_cloud",
        "scene_id": scene_id,
        "selected_frame_names": frame_names,
        "selected_camera_files": camera_files,
        "source_scene_root": source_scene_root,
        "frame_selection": {
            "mode": "full_trajectory_overlapping_geometry_windows",
            "window_count": len(window_records),
            "uses_navigation_labels_or_metrics": False,
        },
        "windows": window_records,
    }
    (args.output_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n"
    )
    calibration = {
        "schema": "nav3r-zplusm-known-camera-multiwindow-calibration/v1",
        "geometry_source": "zplusm_learned_depth_multiwindow_known_camera",
        "reference_depth_used": False,
        "point_level_registration_used": False,
        "known_camera_intrinsics_used": True,
        "known_camera_poses_used": True,
        "uses_navigation_labels_or_metrics": False,
        "window_count": len(window_records),
        "input_points": int(sum(len(part) for part in point_parts)),
        "output_points": int(len(points)),
        "max_points": args.max_points,
    }
    (args.output_dir / "known_camera_calibration.json").write_text(
        json.dumps(calibration, indent=2) + "\n"
    )
    alignment = {
        "schema": "nav3r-zplusm-known-camera-multiwindow-identity-alignment/v1",
        "scene_id": scene_id,
        "source_frame": "habitat_world_xyz_y_up",
        "target_frame": "habitat_world_xyz_y_up",
        "scale": 1.0,
        "rmse_m": float(max(alignment_rmses)),
        "sim3_matrix": np.eye(4, dtype=np.float32).tolist(),
        "training_alignment_allowed": True,
        "quality_claim_allowed": False,
        "window_camera_rmse_m": alignment_rmses,
    }
    (args.output_dir / "sim3_alignment.json").write_text(
        json.dumps(alignment, indent=2) + "\n"
    )
    print(
        json.dumps(
            {
                "status": "complete",
                "scene_id": scene_id,
                "window_count": len(window_records),
                "output_points": int(len(points)),
                "output_dir": str(args.output_dir),
            }
        )
    )


if __name__ == "__main__":
    main()
