"""Calibrate zplusm point maps with navigation sensor intrinsics and poses."""

from __future__ import annotations

import numpy as np


def reproject_zplusm_depth_with_known_cameras(
    point_cloud_world: np.ndarray,
    predicted_poses_c2w_opencv: np.ndarray,
    known_poses_c2w_opengl: np.ndarray,
    known_intrinsics: np.ndarray,
    *,
    pointmap_height: int,
    pointmap_width: int,
    metric_scale: float | np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Keep zplusm depth while replacing its camera rays with known calibration.

    Navigation simulators and robots provide calibrated camera intrinsics and
    egomotion.  zplusm still supplies the learned per-pixel depth; no reference
    depth, point correspondence, or point-level registration is used.
    """

    points = np.asarray(point_cloud_world, dtype=np.float64)
    predicted_poses = np.asarray(predicted_poses_c2w_opencv, dtype=np.float64)
    known_poses = np.asarray(known_poses_c2w_opengl, dtype=np.float64)
    intrinsics = np.asarray(known_intrinsics, dtype=np.float64)
    view_count = len(predicted_poses)
    points_per_view = int(pointmap_height) * int(pointmap_width)
    if points.shape != (view_count * points_per_view, 3):
        raise ValueError(
            f"Expected {(view_count * points_per_view, 3)} points, got {points.shape}"
        )
    if predicted_poses.shape != (view_count, 4, 4):
        raise ValueError("Predicted poses must have shape [V,4,4]")
    if known_poses.shape != (view_count, 4, 4):
        raise ValueError("Known poses must have shape [V,4,4]")
    if intrinsics.shape != (view_count, 3, 3):
        raise ValueError("Known intrinsics must have shape [V,3,3]")
    scales = np.asarray(metric_scale, dtype=np.float64)
    if scales.ndim == 0:
        scales = np.full(view_count, float(scales), dtype=np.float64)
    if scales.shape != (view_count,):
        raise ValueError("metric_scale must be scalar or have shape [V]")
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("metric_scale must be finite and positive")

    rows, cols = np.meshgrid(
        np.arange(pointmap_height, dtype=np.float64),
        np.arange(pointmap_width, dtype=np.float64),
        indexing="ij",
    )
    rows = rows.reshape(-1)
    cols = cols.reshape(-1)
    calibrated = []
    valid_parts = []
    for view_index in range(view_count):
        start = view_index * points_per_view
        stop = start + points_per_view
        source = points[start:stop]
        predicted_pose = predicted_poses[view_index]
        # Stream3R camera axes are OpenCV: +x right, +y down, +z forward.
        source_camera = (
            source - predicted_pose[:3, 3]
        ) @ predicted_pose[:3, :3]
        depth_m = source_camera[:, 2] * scales[view_index]
        k = intrinsics[view_index]
        x = (cols - k[0, 2]) * depth_m / k[0, 0]
        y = -(rows - k[1, 2]) * depth_m / k[1, 1]
        camera_opengl = np.stack((x, y, -depth_m), axis=1)
        pose = known_poses[view_index]
        calibrated.append(camera_opengl @ pose[:3, :3].T + pose[:3, 3])
        valid_parts.append(
            np.isfinite(camera_opengl).all(axis=1)
            & (depth_m >= 0.05)
            & (depth_m <= 12.0)
        )
    return (
        np.concatenate(calibrated).astype(np.float32),
        np.concatenate(valid_parts),
    )


def select_spatial_coverage_points(
    points: np.ndarray,
    confidence: np.ndarray,
    max_points: int,
    *,
    initial_voxel_m: float = 0.03,
) -> np.ndarray:
    """Select one high-confidence representative per adaptive metric voxel."""

    xyz = np.asarray(points, dtype=np.float64)
    conf = np.asarray(confidence, dtype=np.float64).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) != len(conf):
        raise ValueError("points/confidence shape mismatch")
    if max_points <= 0 or len(xyz) <= max_points:
        return np.arange(len(xyz), dtype=np.int64)
    voxel = float(initial_voxel_m)
    if voxel <= 0:
        raise ValueError("initial_voxel_m must be positive")
    origin = xyz.min(axis=0)
    representatives = np.arange(len(xyz), dtype=np.int64)
    for _ in range(32):
        grid = np.floor((xyz - origin) / voxel).astype(np.int64)
        _, inverse = np.unique(grid, axis=0, return_inverse=True)
        order = np.lexsort((-conf, inverse))
        first = np.concatenate(([True], inverse[order][1:] != inverse[order][:-1]))
        representatives = order[first]
        if len(representatives) <= max_points:
            break
        voxel *= 1.15
    if len(representatives) > max_points:
        order = np.argsort(-conf[representatives], kind="stable")[:max_points]
        representatives = representatives[order]
    return np.sort(representatives.astype(np.int64))


def select_multiview_consistent_points(
    points: np.ndarray,
    view_ids: np.ndarray,
    *,
    voxel_m: float,
    minimum_view_support: int,
) -> np.ndarray:
    """Retain points whose metric voxel is observed by enough distinct views."""

    xyz = np.asarray(points, dtype=np.float64)
    views = np.asarray(view_ids, dtype=np.int64).reshape(-1)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or len(xyz) != len(views):
        raise ValueError("points/view_ids shape mismatch")
    if voxel_m <= 0:
        raise ValueError("voxel_m must be positive")
    if minimum_view_support <= 1:
        return np.arange(len(xyz), dtype=np.int64)
    origin = xyz.min(axis=0)
    grid = np.floor((xyz - origin) / float(voxel_m)).astype(np.int64)
    _, inverse = np.unique(grid, axis=0, return_inverse=True)
    view_voxel = np.unique(np.column_stack((inverse, views)), axis=0)
    support = np.bincount(view_voxel[:, 0], minlength=int(inverse.max()) + 1)
    return np.flatnonzero(support[inverse] >= minimum_view_support).astype(np.int64)
