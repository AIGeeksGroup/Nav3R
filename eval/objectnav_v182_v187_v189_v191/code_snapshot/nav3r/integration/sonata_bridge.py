"""Prepare zplusm scene packages for the pretrained Sonata PTv3 encoder."""

from __future__ import annotations

from dataclasses import asdict, replace
from typing import Any, Dict, Mapping, Optional, Sequence

import numpy as np

from .ptv3_bridge import (
    PTV3PreprocessConfig,
    prepare_ptv3_from_navr1_package,
    prepare_ptv3_point_dict,
)
from .sim3_alignment import apply_sim3


def estimate_oriented_normals(
    points_agent: np.ndarray,
    *,
    neighbors: int = 16,
) -> np.ndarray:
    """Estimate PCA normals and orient them approximately toward the agent."""

    points = np.asarray(points_agent, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"Expected points [N,3], got {points.shape}")
    if len(points) < 3:
        radial = -points
        return radial / np.linalg.norm(radial, axis=1, keepdims=True).clip(1e-6)
    try:
        from scipy.spatial import cKDTree

        k = min(max(int(neighbors), 3), len(points))
        _, indices = cKDTree(points).query(points, k=k, workers=-1)
        local = points[indices]
        centered = local - local.mean(axis=1, keepdims=True)
        covariance = np.einsum("nki,nkj->nij", centered, centered) / float(k)
        _, eigenvectors = np.linalg.eigh(covariance)
        normals = eigenvectors[:, :, 0]
    except (ImportError, TypeError):
        # The radial fallback keeps the pipeline usable in a minimal CPU test
        # environment; the L40S Sonata environment includes SciPy.
        normals = -points
    norms = np.linalg.norm(normals, axis=1, keepdims=True)
    fallback = -points / np.linalg.norm(points, axis=1, keepdims=True).clip(1e-6)
    normals = np.where(norms > 1e-6, normals / norms.clip(1e-6), fallback)
    toward_agent = -points
    flip = np.sum(normals * toward_agent, axis=1) < 0
    normals[flip] *= -1.0
    return normals.astype(np.float32)


def prepare_sonata_from_ptv3_point_dict(
    point_dict: Mapping[str, Any],
    *,
    config: PTV3PreprocessConfig,
    normal_neighbors: int = 16,
) -> Dict[str, Any]:
    """Convert the canonical 6-D navigation input to Sonata's verified 9-D input."""

    required = {
        "coord",
        "feat",
        "batch",
        "offset",
        "confidence",
        "confidence_feature",
        "metadata",
    }
    missing = sorted(required.difference(point_dict))
    if missing:
        raise KeyError(f"Missing canonical PTv3 fields for Sonata: {missing}")
    return _prepare_sonata_from_base(
        point_dict,
        config=config,
        normal_neighbors=normal_neighbors,
    )


def prepare_sonata_from_navr1_package(
    package: Mapping[str, np.ndarray],
    *,
    current_view: int = -1,
    config: Optional[PTV3PreprocessConfig] = None,
    normal_neighbors: int = 16,
) -> Dict[str, Any]:
    """Create Sonata's pretrained 9-D input while retaining ego geometry.

    Sonata was pretrained on ``[centered_coord, color, normal]``.  The original
    agent-relative coordinate and zplusm confidence are also returned as
    auxiliary fields; :class:`PTV3TokenEncoder` pools them through Sonata's
    recorded hierarchy and adds them back to the navigation tokens.
    """

    # Downsampled zplusm scene packages are much sparser than Sonata's original
    # indoor scans.  At 5 cm the verified 8-frame HM3D package has only 105
    # trusted voxels; 2 cm preserves 286 and clears the 128-point safety floor.
    # The independent navigation geometry gate continues to use a 5 cm grid.
    cfg = config or PTV3PreprocessConfig(grid_size_m=0.02)
    base = prepare_ptv3_from_navr1_package(
        package, current_view=current_view, config=cfg
    )
    prepared = _prepare_sonata_from_base(
        base, config=cfg, normal_neighbors=normal_neighbors
    )
    source_indices = np.asarray(prepared["source_indices"], dtype=np.int64)
    source_count = len(np.asarray(package["point_cloud_world"]))
    for source_key, destination_key in (
        ("point_observation_count", "observation_count"),
        ("point_age", "age"),
    ):
        value = package.get(source_key)
        if value is None:
            continue
        value = np.asarray(value, dtype=np.float32).reshape(-1)
        if value.shape != (source_count,):
            raise ValueError(
                f"{source_key} must align with point_cloud_world: "
                f"{value.shape} != {(source_count,)}"
            )
        prepared[destination_key] = value[source_indices]
    return prepared


def prepare_sonata_from_sim3_aligned_navr1_package(
    package: Mapping[str, np.ndarray],
    *,
    sim3_reconstruction_to_habitat: np.ndarray,
    reference_camera_c2w_opengl: np.ndarray,
    config: Optional[PTV3PreprocessConfig] = None,
    normal_neighbors: int = 16,
) -> Dict[str, Any]:
    """Prepare a scene package in one fixed Habitat reference-agent frame.

    This is the leakage-safe offline-training path: the reconstructed global
    frame is first aligned to Habitat with camera-center Sim(3), then both point
    tokens and every MTU3D decision sample use the same synchronized reference
    camera.  A single scene cloud can therefore supervise many decisions without
    pretending they share each decision's current-agent frame.
    """

    cfg = config or PTV3PreprocessConfig(grid_size_m=0.02)
    base = _prepare_sim3_aligned_ptv3_base(
        package,
        sim3_reconstruction_to_habitat=sim3_reconstruction_to_habitat,
        reference_camera_c2w_opengl=reference_camera_c2w_opengl,
        config=cfg,
    )
    prepared = _prepare_sonata_from_base(
        base, config=cfg, normal_neighbors=normal_neighbors
    )
    source_indices = np.asarray(prepared["source_indices"], dtype=np.int64)
    source_count = len(np.asarray(package["point_cloud_world"]))
    for source_key, destination_key in (
        ("point_observation_count", "observation_count"),
        ("point_age", "age"),
    ):
        value = package.get(source_key)
        if value is None:
            continue
        value = np.asarray(value, dtype=np.float32).reshape(-1)
        if value.shape != (source_count,):
            raise ValueError(
                f"{source_key} must align with point_cloud_world: "
                f"{value.shape} != {(source_count,)}"
            )
        prepared[destination_key] = value[source_indices]
    return prepared


def _prepare_sim3_aligned_ptv3_base(
    package: Mapping[str, np.ndarray],
    *,
    sim3_reconstruction_to_habitat: np.ndarray,
    reference_camera_c2w_opengl: np.ndarray,
    config: PTV3PreprocessConfig,
) -> Dict[str, Any]:
    """Apply Sim(3) and fixed-reference geometry without estimating normals."""

    required = {"point_cloud_world", "point_colors_uint8", "point_confidence"}
    missing = sorted(required.difference(package))
    if missing:
        raise KeyError(f"Missing Nav-R1 scene-package fields: {missing}")
    points_habitat = apply_sim3(
        np.asarray(package["point_cloud_world"], dtype=np.float32),
        np.asarray(sim3_reconstruction_to_habitat, dtype=np.float32),
    ).astype(np.float32)
    pose = np.asarray(reference_camera_c2w_opengl, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError(f"reference_camera_c2w_opengl must be [4,4], got {pose.shape}")
    camera_gl = (points_habitat - pose[:3, 3]) @ pose[:3, :3]
    points_reference_agent = np.stack(
        [camera_gl[:, 0], -camera_gl[:, 2], camera_gl[:, 1]], axis=1
    )
    # prepare_ptv3_point_dict accepts OpenCV camera coordinates before exposing
    # x-right/y-forward/z-up. This inverse map preserves the aligned coordinates.
    points_as_opencv = np.stack(
        [
            points_reference_agent[:, 0],
            -points_reference_agent[:, 2],
            points_reference_agent[:, 1],
        ],
        axis=1,
    )
    base = prepare_ptv3_point_dict(
        world_points=points_as_opencv,
        confidence=np.asarray(package["point_confidence"]),
        extrinsic_w2c=np.eye(4, dtype=np.float32),
        colors=np.asarray(package["point_colors_uint8"]),
        config=config,
    )
    base["metadata"].update(
        {
            "source_schema": "nav3r-navr1-scene/v1+habitat-sim3",
            "coordinate_frame": "fixed_reference_agent_metric_x_right_y_forward_z_up",
            "sim3_reconstruction_to_habitat": np.asarray(
                sim3_reconstruction_to_habitat
            ).astype(float).tolist(),
            "reference_camera_c2w_opengl": pose.astype(float).tolist(),
        }
    )
    return base


def select_fixed_reference_camera(
    package: Mapping[str, np.ndarray],
    *,
    sim3_reconstruction_to_habitat: np.ndarray,
    camera_poses_c2w_opengl: Sequence[np.ndarray],
    config: Optional[PTV3PreprocessConfig] = None,
    grid_size_candidates_m: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Choose the synchronized camera retaining the most trusted PTv3 voxels.

    Candidate scoring keeps every production filter unchanged. Only the safety
    floor is temporarily set to one so that weak candidates can be measured;
    the selected candidate is still required to meet the original floor.
    """

    cfg = config or PTV3PreprocessConfig(grid_size_m=0.02)
    cfg.validate()
    grid_sizes = tuple(
        float(value)
        for value in (grid_size_candidates_m or (cfg.grid_size_m,))
    )
    if not grid_sizes or any(value <= 0 for value in grid_sizes):
        raise ValueError("grid_size_candidates_m must contain positive values")
    # Always prefer the coarsest sufficient representation. This bounds memory
    # while allowing compact reconstructed scenes to retain spatial structure.
    grid_sizes = tuple(sorted(set(grid_sizes), reverse=True))
    grid_trials = []
    selected_trial = None
    for grid_size in grid_sizes:
        scoring_cfg = replace(cfg, grid_size_m=grid_size, min_points=1)
        candidates = []
        best_index = None
        best_voxels = -1
        for index, pose in enumerate(camera_poses_c2w_opengl):
            try:
                base = _prepare_sim3_aligned_ptv3_base(
                    package,
                    sim3_reconstruction_to_habitat=sim3_reconstruction_to_habitat,
                    reference_camera_c2w_opengl=np.asarray(pose),
                    config=scoring_cfg,
                )
                metadata = base["metadata"]
                voxels = int(metadata["output_voxels"])
                candidate = {
                    "index": int(index),
                    "status": "valid",
                    "trusted_points_before_voxelization": int(
                        metadata["trusted_points_before_voxelization"]
                    ),
                    "trusted_voxels": voxels,
                    "confidence_threshold": float(metadata["confidence_threshold"]),
                }
                if voxels > best_voxels:
                    best_index = index
                    best_voxels = voxels
            except ValueError as error:
                candidate = {
                    "index": int(index),
                    "status": "invalid",
                    "error": str(error),
                    "trusted_voxels": 0,
                }
            candidates.append(candidate)
        trial = {
            "grid_size_m": grid_size,
            "best_camera_index": best_index,
            "best_trusted_voxels": max(best_voxels, 0),
            "meets_minimum_trusted_voxels": best_voxels >= cfg.min_points,
            "candidates": candidates,
        }
        grid_trials.append(trial)
        if trial["meets_minimum_trusted_voxels"]:
            selected_trial = trial
            break
    if selected_trial is None:
        selected_trial = max(grid_trials, key=lambda item: item["best_trusted_voxels"])
    best_index = selected_trial["best_camera_index"]
    best_voxels = selected_trial["best_trusted_voxels"]
    if best_index is None:
        raise ValueError(
            "No synchronized reference retains a finite, confident in-range point"
        )
    selected_cfg = replace(cfg, grid_size_m=selected_trial["grid_size_m"])
    return {
        "selected_index": int(best_index),
        "selected_pose_c2w_opengl": np.asarray(
            camera_poses_c2w_opengl[best_index], dtype=np.float32
        ),
        "trusted_voxels": int(best_voxels),
        "minimum_trusted_voxels": int(cfg.min_points),
        "meets_minimum_trusted_voxels": bool(best_voxels >= cfg.min_points),
        "selection_rule": (
            "coarsest_grid_meeting_minimum_then_max_trusted_voxels_then_"
            "lowest_synchronized_index"
        ),
        "preprocess_config": asdict(selected_cfg),
        "candidates": selected_trial["candidates"],
        "grid_trials": grid_trials,
    }


def _prepare_sonata_from_base(
    base: Mapping[str, Any],
    *,
    config: PTV3PreprocessConfig,
    normal_neighbors: int,
) -> Dict[str, Any]:
    cfg = config
    agent_coord = np.asarray(base["coord"], dtype=np.float32)
    coord_min = agent_coord.min(axis=0)
    coord_max = agent_coord.max(axis=0)
    center_shift = np.asarray(
        [
            (coord_min[0] + coord_max[0]) / 2.0,
            (coord_min[1] + coord_max[1]) / 2.0,
            coord_min[2],
        ],
        dtype=np.float32,
    )
    coord = agent_coord - center_shift
    grid_origin = coord.min(axis=0)
    grid_coord = np.floor((coord - grid_origin) / cfg.grid_size_m).astype(np.int32)
    color = ((np.asarray(base["feat"][:, :3]) + 1.0) / 2.0).astype(np.float32)
    normal = estimate_oriented_normals(agent_coord, neighbors=normal_neighbors)
    feat = np.concatenate([coord, color, normal], axis=1).astype(np.float32)

    metadata = dict(base["metadata"])
    metadata.update(
        {
            "schema": "nav3r-sonata-input/v1",
            "backbone_feature_schema": [
                "centered_x",
                "centered_y",
                "centered_z",
                "red_0_1",
                "green_0_1",
                "blue_0_1",
                "normal_x",
                "normal_y",
                "normal_z",
            ],
            "center_shift_agent_m": center_shift.astype(float).tolist(),
            "confidence_fusion": "hierarchy-pooled auxiliary token bias",
            "agent_coord_fusion": "hierarchy-pooled auxiliary token bias",
            "normal_neighbors": int(normal_neighbors),
        }
    )
    return {
        "coord": coord,
        "grid_coord": grid_coord,
        "feat": feat,
        "batch": np.asarray(base["batch"], dtype=np.int64),
        "offset": np.asarray(base["offset"], dtype=np.int64),
        "confidence": np.asarray(base["confidence"], dtype=np.float32),
        "confidence_feature": np.asarray(base["confidence_feature"], dtype=np.float32),
        "agent_coord": agent_coord,
        "source_indices": np.asarray(
            base.get("source_indices", np.arange(agent_coord.shape[0])),
            dtype=np.int64,
        ),
        "metadata": metadata,
    }
