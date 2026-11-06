#!/usr/bin/env python3
"""Estimate per-view metric depth scales from RGB correspondences and known cameras.

This is a calibration-only bridge.  It uses RGB images, navigation camera
intrinsics, and navigation camera poses.  It does not read reference depth or
perform point-cloud registration.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def apply_scene_scale_reliability_gate(
    estimated_scales: np.ndarray,
    *,
    total_accepted_matches: int,
    minimum_total_accepted_matches: int,
    minimum_reliable_scene_scale: float,
    maximum_reliable_scene_scale: float,
) -> tuple[np.ndarray, dict[str, object]]:
    """Return safe per-view scales and an auditable, depth-free decision.

    The camera-trajectory Sim(3) already provides the metric scene scale. RGB
    triangulation is therefore only allowed to make a modest refinement. A
    scene-wide correction outside the configured trust interval is treated as
    an ill-conditioned sparse-triangulation estimate and falls back to the
    camera-only scale instead of corrupting every predicted depth map.
    """

    scales = np.asarray(estimated_scales, dtype=np.float64)
    finite = scales[np.isfinite(scales)]
    reasons: list[str] = []
    if finite.size == 0:
        reasons.append("no_finite_scale_estimates")
        scene_scale = float("nan")
    else:
        scene_scale = float(np.median(finite))
        if scene_scale < minimum_reliable_scene_scale:
            reasons.append("scene_scale_below_reliable_range")
        if scene_scale > maximum_reliable_scene_scale:
            reasons.append("scene_scale_above_reliable_range")
    if total_accepted_matches < minimum_total_accepted_matches:
        reasons.append("insufficient_total_accepted_matches")

    applied = not reasons
    safe_scales = scales.copy() if applied else np.ones_like(scales)
    decision: dict[str, object] = {
        "status": "applied" if applied else "fallback_global_camera_scale",
        "applied": applied,
        "reasons": reasons,
        "scene_scale_median": scene_scale,
        "total_accepted_matches": int(total_accepted_matches),
        "minimum_total_accepted_matches": int(minimum_total_accepted_matches),
        "minimum_reliable_scene_scale": float(minimum_reliable_scene_scale),
        "maximum_reliable_scene_scale": float(maximum_reliable_scene_scale),
    }
    return safe_scales, decision


def _projection_opencv(pose_c2w_opengl: np.ndarray, intrinsics: np.ndarray) -> np.ndarray:
    cv_to_gl = np.diag([1.0, -1.0, -1.0])
    rotation_c2w_cv = pose_c2w_opengl[:3, :3] @ cv_to_gl
    rotation_w2c_cv = rotation_c2w_cv.T
    translation_w2c_cv = -rotation_w2c_cv @ pose_c2w_opengl[:3, 3]
    return intrinsics @ np.column_stack((rotation_w2c_cv, translation_w2c_cv))


def _sample_nearest(values: np.ndarray, xy: np.ndarray) -> np.ndarray:
    x = np.clip(np.rint(xy[:, 0]).astype(np.int64), 0, values.shape[1] - 1)
    y = np.clip(np.rint(xy[:, 1]).astype(np.int64), 0, values.shape[0] - 1)
    return values[y, x]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-package", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pointmap-height", type=int, default=392)
    parser.add_argument("--pointmap-width", type=int, default=518)
    parser.add_argument("--ratio-test", type=float, default=0.75)
    parser.add_argument("--max-reprojection-error-px", type=float, default=2.0)
    parser.add_argument("--minimum-triangulation-angle-deg", type=float, default=1.0)
    parser.add_argument("--minimum-samples-per-view", type=int, default=20)
    parser.add_argument("--minimum-total-accepted-matches", type=int, default=128)
    parser.add_argument("--minimum-reliable-scene-scale", type=float, default=0.85)
    parser.add_argument("--maximum-reliable-scene-scale", type=float, default=1.15)
    args = parser.parse_args()

    provenance = json.loads(args.provenance.read_text(encoding="utf-8"))
    alignment = json.loads(args.alignment.read_text(encoding="utf-8"))
    with np.load(args.input_package, allow_pickle=False) as package:
        points = np.asarray(package["point_cloud_world"], dtype=np.float64)
        predicted_poses = np.asarray(package["poses_c2w"], dtype=np.float64)
        confidence = np.asarray(package["point_confidence"], dtype=np.float64)

    frame_names = provenance["selected_frame_names"]
    view_count = len(frame_names)
    points_per_view = args.pointmap_height * args.pointmap_width
    if points.shape != (view_count * points_per_view, 3):
        raise ValueError("Dense point-map package is required")

    known_poses = []
    known_intrinsics = []
    images = []
    scene_root = Path(provenance["source_scene_root"])
    for camera_path, frame_name in zip(provenance["selected_camera_files"], frame_names):
        with np.load(camera_path, allow_pickle=False) as camera:
            pose = np.asarray(camera["pose"], dtype=np.float64)
            intrinsics = np.asarray(camera["intrinsics"], dtype=np.float64)
        rgb_path = scene_root / "color" / frame_name
        if not rgb_path.is_file():
            rgb_path = scene_root / "rgb" / frame_name
        if not rgb_path.is_file():
            rgb_path = scene_root / "images" / frame_name
        if not rgb_path.is_file():
            raise FileNotFoundError(f"RGB frame not found: {frame_name}")
        with Image.open(rgb_path) as image:
            source_width, source_height = image.size
            rgb = np.asarray(
                image.convert("RGB").resize(
                    (args.pointmap_width, args.pointmap_height), Image.Resampling.BILINEAR
                )
            )
        intrinsics[0, :] *= args.pointmap_width / source_width
        intrinsics[1, :] *= args.pointmap_height / source_height
        known_poses.append(pose)
        known_intrinsics.append(intrinsics)
        images.append(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    known_poses = np.stack(known_poses)
    known_intrinsics = np.stack(known_intrinsics)

    global_scale = float(alignment["scale"])
    depth_maps = []
    confidence_maps = []
    for view_index in range(view_count):
        start = view_index * points_per_view
        stop = start + points_per_view
        source = points[start:stop]
        pose = predicted_poses[view_index]
        camera_points = (source - pose[:3, 3]) @ pose[:3, :3]
        depth_maps.append(
            (camera_points[:, 2] * global_scale).reshape(
                args.pointmap_height, args.pointmap_width
            )
        )
        confidence_maps.append(
            confidence[start:stop].reshape(args.pointmap_height, args.pointmap_width)
        )

    sift = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.01)
    features = [sift.detectAndCompute(image, None) for image in images]
    projections = [
        _projection_opencv(pose, intrinsics)
        for pose, intrinsics in zip(known_poses, known_intrinsics)
    ]
    samples: list[list[dict[str, float]]] = [[] for _ in range(view_count)]
    pair_summaries = []
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    for left in range(view_count):
        keypoints_left, descriptors_left = features[left]
        if descriptors_left is None:
            continue
        for right in range(left + 1, view_count):
            keypoints_right, descriptors_right = features[right]
            if descriptors_right is None:
                continue
            forward = matcher.knnMatch(descriptors_left, descriptors_right, k=2)
            reverse = matcher.knnMatch(descriptors_right, descriptors_left, k=2)
            reverse_good = {
                match.queryIdx: match.trainIdx
                for match, second in reverse
                if match.distance < args.ratio_test * second.distance
            }
            matches = [
                match
                for match, second in forward
                if match.distance < args.ratio_test * second.distance
                and reverse_good.get(match.trainIdx) == match.queryIdx
            ]
            if len(matches) < 8:
                continue
            xy_left = np.asarray([keypoints_left[m.queryIdx].pt for m in matches])
            xy_right = np.asarray([keypoints_right[m.trainIdx].pt for m in matches])
            homogeneous = cv2.triangulatePoints(
                projections[left], projections[right], xy_left.T, xy_right.T
            )
            world = (homogeneous[:3] / homogeneous[3:4]).T
            valid = np.isfinite(world).all(axis=1)
            metric_depths = []
            reprojection_errors = []
            for view_index, xy in ((left, xy_left), (right, xy_right)):
                projection = projections[view_index]
                projected = (projection @ np.column_stack((world, np.ones(len(world)))).T).T
                projected_xy = projected[:, :2] / projected[:, 2:3]
                reprojection_errors.append(np.linalg.norm(projected_xy - xy, axis=1))
                cv_to_gl = np.diag([1.0, -1.0, -1.0])
                rotation_c2w_cv = known_poses[view_index, :3, :3] @ cv_to_gl
                camera = (world - known_poses[view_index, :3, 3]) @ rotation_c2w_cv
                metric_depths.append(camera[:, 2])
            valid &= metric_depths[0] > 0.05
            valid &= metric_depths[1] > 0.05
            valid &= metric_depths[0] < 12.0
            valid &= metric_depths[1] < 12.0
            valid &= reprojection_errors[0] <= args.max_reprojection_error_px
            valid &= reprojection_errors[1] <= args.max_reprojection_error_px
            rays_left = world - known_poses[left, :3, 3]
            rays_right = world - known_poses[right, :3, 3]
            cosine = np.sum(rays_left * rays_right, axis=1) / np.maximum(
                np.linalg.norm(rays_left, axis=1) * np.linalg.norm(rays_right, axis=1),
                1e-9,
            )
            angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
            valid &= angles >= args.minimum_triangulation_angle_deg
            accepted = int(valid.sum())
            pair_summaries.append(
                {"left": left, "right": right, "matches": len(matches), "accepted": accepted}
            )
            if accepted == 0:
                continue
            for view_index, xy, metric_depth in (
                (left, xy_left, metric_depths[0]),
                (right, xy_right, metric_depths[1]),
            ):
                predicted_depth = _sample_nearest(depth_maps[view_index], xy)
                point_confidence = _sample_nearest(confidence_maps[view_index], xy)
                ratio = metric_depth / np.maximum(predicted_depth, 1e-9)
                sample_valid = valid & np.isfinite(ratio) & (ratio >= 0.5) & (ratio <= 2.0)
                for value, conf in zip(ratio[sample_valid], point_confidence[sample_valid]):
                    samples[view_index].append({"ratio": float(value), "confidence": float(conf)})

    estimates = []
    raw_scales = []
    for view_index, view_samples in enumerate(samples):
        ratios = np.asarray([item["ratio"] for item in view_samples], dtype=np.float64)
        if len(ratios) >= args.minimum_samples_per_view:
            log_ratio = np.log(ratios)
            center = float(np.median(log_ratio))
            mad = float(np.median(np.abs(log_ratio - center)))
            keep = np.abs(log_ratio - center) <= max(3.0 * 1.4826 * mad, 0.03)
            filtered = ratios[keep]
            scale = float(np.median(filtered))
            dispersion = float(np.median(np.abs(np.log(filtered) - np.log(scale))))
        else:
            filtered = np.empty(0)
            scale = float("nan")
            dispersion = float("nan")
        raw_scales.append(scale)
        estimates.append(
            {
                "view_index": view_index,
                "samples": int(len(ratios)),
                "inliers": int(len(filtered)),
                "scale_refinement": scale,
                "log_mad": dispersion,
            }
        )
    valid_scales = np.isfinite(raw_scales)
    if not np.any(valid_scales):
        raise RuntimeError("No view has enough reliable RGB triangulation samples")
    indices = np.arange(view_count)
    filled_scales = np.interp(
        indices,
        indices[valid_scales],
        np.asarray(raw_scales)[valid_scales],
    )
    # Guard against individual sparse-match outliers while retaining gradual drift.
    global_median = float(np.median(filled_scales))
    filled_scales = np.clip(filled_scales, global_median * 0.8, global_median * 1.2)
    for estimate, filled in zip(estimates, filled_scales):
        estimate["filled_scale_refinement"] = float(filled)

    total_accepted_matches = int(sum(item["accepted"] for item in pair_summaries))
    applied_scales, scale_reliability = apply_scene_scale_reliability_gate(
        filled_scales,
        total_accepted_matches=total_accepted_matches,
        minimum_total_accepted_matches=args.minimum_total_accepted_matches,
        minimum_reliable_scene_scale=args.minimum_reliable_scene_scale,
        maximum_reliable_scene_scale=args.maximum_reliable_scene_scale,
    )

    payload = {
        "schema": "nav3r-zplusm-rgb-depth-scale/v1",
        "scene_id": provenance["scene_id"],
        "reference_depth_used": False,
        "point_level_registration_used": False,
        "rgb_correspondences_used": True,
        "known_camera_intrinsics_used": True,
        "known_camera_poses_used": True,
        "global_camera_sim3_scale": global_scale,
        "estimated_per_view_scale_refinement": filled_scales.tolist(),
        "per_view_scale_refinement": applied_scales.tolist(),
        "scale_reliability": scale_reliability,
        "estimates": estimates,
        "pairs": pair_summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
