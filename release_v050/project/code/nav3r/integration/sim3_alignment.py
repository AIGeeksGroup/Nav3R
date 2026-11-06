"""Similarity alignment between reconstruction and simulator world frames."""

from __future__ import annotations

from typing import Dict

import numpy as np


def estimate_sim3(
    source_xyz: np.ndarray,
    target_xyz: np.ndarray,
) -> Dict[str, np.ndarray | float]:
    """Estimate target ~= scale * rotation @ source + translation (Umeyama)."""

    source = np.asarray(source_xyz, dtype=np.float64)
    target = np.asarray(target_xyz, dtype=np.float64)
    if source.shape != target.shape or source.ndim != 2 or source.shape[1] != 3:
        raise ValueError(f"Expected matching [N,3] arrays, got {source.shape}, {target.shape}")
    if len(source) < 3:
        raise ValueError("At least three camera correspondences are required")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    source_variance = float(np.mean(np.sum(source_centered**2, axis=1)))
    if source_variance <= 1e-12:
        raise ValueError("Source camera centers are degenerate")
    covariance = target_centered.T @ source_centered / float(len(source))
    left, singular, right_t = np.linalg.svd(covariance)
    correction = np.eye(3, dtype=np.float64)
    if np.linalg.det(left @ right_t) < 0:
        correction[-1, -1] = -1.0
    rotation = left @ correction @ right_t
    scale = float(np.sum(singular * np.diag(correction)) / source_variance)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError(f"Estimated non-positive similarity scale: {scale}")
    translation = target_mean - scale * (rotation @ source_mean)
    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, :3] = scale * rotation
    matrix[:3, 3] = translation
    aligned = apply_sim3(source, matrix)
    errors = np.linalg.norm(aligned - target, axis=1)
    return {
        "matrix": matrix.astype(np.float32),
        "rotation": rotation.astype(np.float32),
        "translation": translation.astype(np.float32),
        "scale": scale,
        "rmse_m": float(np.sqrt(np.mean(errors**2))),
        "median_error_m": float(np.median(errors)),
        "max_error_m": float(errors.max()),
        "rotation_determinant": float(np.linalg.det(rotation)),
    }


def apply_sim3(points_xyz: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    points = np.asarray(points_xyz)
    transform = np.asarray(matrix)
    if points.shape[-1] != 3 or transform.shape != (4, 4):
        raise ValueError(f"Invalid point/transform shapes: {points.shape}, {transform.shape}")
    flat = points.reshape(-1, 3)
    aligned = flat @ transform[:3, :3].T + transform[:3, 3]
    return aligned.reshape(points.shape)
