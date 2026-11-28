#!/usr/bin/env python3
"""Reproject a dense zplusm package with known navigation camera calibration."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nav3r.integration.zplusm_calibration import (
    reproject_zplusm_depth_with_known_cameras,
    select_multiview_consistent_points,
    select_spatial_coverage_points,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-package", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--output-package", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-alignment", type=Path, required=True)
    parser.add_argument("--rgb-scale-calibration", type=Path)
    parser.add_argument("--pointmap-height", type=int, default=392)
    parser.add_argument("--pointmap-width", type=int, default=518)
    parser.add_argument("--max-points", type=int, default=0)
    parser.add_argument("--support-voxel-m", type=float, default=0.0)
    parser.add_argument("--minimum-view-support", type=int, default=1)
    parser.add_argument("--minimum-output-confidence-percentile", type=float, default=0.0)
    parser.add_argument("--drop-confidence-floor", action="store_true")
    parser.add_argument("--confidence-floor-epsilon", type=float, default=1e-5)
    args = parser.parse_args()

    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    with np.load(args.input_package, allow_pickle=False) as package:
        payload = {key: np.asarray(package[key]) for key in package.files}
    known_poses = []
    known_intrinsics = []
    source_scene_root = Path(provenance["source_scene_root"])
    for camera_path, frame_name in zip(
        provenance["selected_camera_files"], provenance["selected_frame_names"]
    ):
        with np.load(camera_path, allow_pickle=False) as camera:
            known_poses.append(np.asarray(camera["pose"], dtype=np.float64))
            intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
        depth_path = source_scene_root / "depth" / f"{Path(frame_name).stem}.png"
        with Image.open(depth_path) as depth_image:
            source_width, source_height = depth_image.size
        intrinsics[0, :] *= args.pointmap_width / source_width
        intrinsics[1, :] *= args.pointmap_height / source_height
        known_intrinsics.append(intrinsics)
    known_poses = np.stack(known_poses)
    known_intrinsics = np.stack(known_intrinsics)

    global_scale = float(alignment["scale"])
    per_view_refinement = np.ones(len(known_poses), dtype=np.float64)
    rgb_scale_payload = None
    if args.rgb_scale_calibration is not None:
        rgb_scale_payload = json.loads(
            args.rgb_scale_calibration.read_text(encoding="utf-8")
        )
        if rgb_scale_payload.get("reference_depth_used") is not False:
            raise ValueError("RGB scale calibration provenance is not depth-free")
        per_view_refinement = np.asarray(
            rgb_scale_payload["per_view_scale_refinement"], dtype=np.float64
        )
        if per_view_refinement.shape != (len(known_poses),):
            raise ValueError("RGB scale calibration view count mismatch")
    calibrated, valid = reproject_zplusm_depth_with_known_cameras(
        payload["point_cloud_world"],
        payload["poses_c2w"],
        known_poses,
        known_intrinsics,
        pointmap_height=args.pointmap_height,
        pointmap_width=args.pointmap_width,
        metric_scale=global_scale * per_view_refinement,
    )
    confidence = payload["point_confidence"][valid]
    calibrated = calibrated[valid]
    colors = payload["point_colors_uint8"][valid]
    points_per_view = args.pointmap_height * args.pointmap_width
    view_ids = np.repeat(np.arange(len(known_poses)), points_per_view)[valid]
    support_input_points = int(len(calibrated))
    if args.minimum_view_support > 1:
        support_selected = select_multiview_consistent_points(
            calibrated,
            view_ids,
            voxel_m=args.support_voxel_m,
            minimum_view_support=args.minimum_view_support,
        )
        calibrated = calibrated[support_selected]
        confidence = confidence[support_selected]
        colors = colors[support_selected]
        view_ids = view_ids[support_selected]
    selected = select_spatial_coverage_points(
        calibrated, confidence, args.max_points
    )
    calibrated = calibrated[selected]
    confidence = confidence[selected]
    colors = colors[selected]
    view_ids = view_ids[selected]
    output_before_confidence_filter = int(len(confidence))
    confidence_floor = float(np.min(confidence))
    if args.drop_confidence_floor:
        keep_above_floor = confidence > confidence_floor + args.confidence_floor_epsilon
        if np.any(keep_above_floor):
            calibrated = calibrated[keep_above_floor]
            confidence = confidence[keep_above_floor]
            colors = colors[keep_above_floor]
            view_ids = view_ids[keep_above_floor]
    if not 0.0 <= args.minimum_output_confidence_percentile < 100.0:
        raise ValueError("minimum output confidence percentile must be in [0,100)")
    if args.minimum_output_confidence_percentile > 0.0:
        confidence_cutoff = float(
            np.percentile(confidence, args.minimum_output_confidence_percentile)
        )
        keep = confidence >= confidence_cutoff
        calibrated = calibrated[keep]
        confidence = confidence[keep]
        colors = colors[keep]
        view_ids = view_ids[keep]
    else:
        confidence_cutoff = None
    center = np.median(calibrated, axis=0).astype(np.float32)
    radii = np.linalg.norm(calibrated - center, axis=1)
    scale = float(np.percentile(radii, 95.0))
    normalized = ((calibrated - center) / max(scale, 1e-6)).astype(np.float32)

    payload.update(
        point_cloud_world=calibrated,
        point_cloud_normalized=normalized,
        point_colors_uint8=colors,
        point_confidence=confidence,
        point_center=center,
        point_scale=np.asarray([scale], dtype=np.float32),
        point_view_ids=view_ids.astype(np.int16),
        poses_c2w=known_poses.astype(np.float32),
        intrinsics=known_intrinsics.astype(np.float32),
    )
    args.output_package.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.output_package, **payload)
    manifest = {
        "schema": "nav3r-zplusm-known-camera-calibration/v1",
        "geometry_source": "zplusm_learned_depth_reprojected_with_navigation_camera_calibration",
        "reference_depth_used": False,
        "point_level_registration_used": False,
        "known_camera_intrinsics_used": True,
        "known_camera_poses_used": True,
        "camera_scale_source": "camera_trajectory_sim3",
        "rgb_depth_scale_refinement_requested": rgb_scale_payload is not None,
        "rgb_depth_scale_refinement_used": bool(
            rgb_scale_payload is not None
            and rgb_scale_payload.get("scale_reliability", {}).get("applied", True)
        ),
        "rgb_depth_scale_reliability": (
            rgb_scale_payload.get("scale_reliability")
            if rgb_scale_payload is not None
            else None
        ),
        "per_view_scale_refinement": per_view_refinement.tolist(),
        "multiview_support_voxel_m": float(args.support_voxel_m),
        "minimum_view_support": int(args.minimum_view_support),
        "support_input_points": support_input_points,
        "support_retained_points": int(len(support_selected)) if args.minimum_view_support > 1 else support_input_points,
        "minimum_output_confidence_percentile": float(args.minimum_output_confidence_percentile),
        "output_confidence_cutoff": confidence_cutoff,
        "confidence_floor_filter_used": bool(args.drop_confidence_floor),
        "confidence_floor": confidence_floor,
        "confidence_floor_epsilon": float(args.confidence_floor_epsilon),
        "confidence_floor_input_points": output_before_confidence_filter,
        "confidence_floor_retained_points": int(len(confidence)) if args.minimum_output_confidence_percentile == 0.0 else None,
        "input_points": int(len(valid)),
        "valid_points": int(valid.sum()),
        "output_points": int(len(calibrated)),
        "max_points": int(args.max_points),
        "pointmap_hw": [args.pointmap_height, args.pointmap_width],
    }
    args.output_manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    identity_alignment = {
        "schema": "nav3r-zplusm-known-camera-identity-alignment/v1",
        "scene_id": provenance["scene_id"],
        "source_frame": "habitat_world_xyz_y_up",
        "target_frame": "habitat_world_xyz_y_up",
        "scale": 1.0,
        "rmse_m": float(alignment["rmse_m"]),
        "sim3_matrix": np.eye(4, dtype=np.float32).tolist(),
        "training_alignment_allowed": True,
        "quality_claim_allowed": False,
        "original_camera_sim3_scale": float(alignment["scale"]),
    }
    args.output_alignment.write_text(
        json.dumps(identity_alignment, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
