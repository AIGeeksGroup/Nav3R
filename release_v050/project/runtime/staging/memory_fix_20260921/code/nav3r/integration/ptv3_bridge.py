"""Bridge Nav3R reconstruction output to the official Point Transformer V3.

This module deliberately keeps the geometry preparation independent from the
CUDA-only PTv3 dependencies.  It can therefore be unit-tested on a CPU machine,
while the returned dictionary follows the detached official PTv3 contract:
``feat``, ``coord``, ``grid_coord`` and ``batch``/``offset``.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Dict, Mapping, Optional

import os
import numpy as np


PTV3_FEATURE_SCHEMA = (
    "red_normalized",
    "green_normalized",
    "blue_normalized",
    "zplusm_confidence_normalized",
    "agent_height_normalized",
    "agent_range_normalized",
)


@dataclass(frozen=True)
class PTV3PreprocessConfig:
    """Parameters for deterministic reconstruction-to-PTv3 preprocessing."""

    grid_size_m: float = 0.05
    max_points: int = 32768
    min_points: int = 128
    min_confidence: float = 1e-5
    confidence_percentile: float = 25.0
    max_range_m: float = 12.0

    def validate(self) -> None:
        if self.grid_size_m <= 0:
            raise ValueError("grid_size_m must be positive")
        if self.max_points < 1:
            raise ValueError("max_points must be positive")
        if self.min_points < 1 or self.min_points > self.max_points:
            raise ValueError("min_points must be in [1, max_points]")
        if not 0.0 <= self.confidence_percentile <= 100.0:
            raise ValueError("confidence_percentile must be in [0, 100]")
        if self.max_range_m <= 0:
            raise ValueError("max_range_m must be positive")


def _as_w2c_matrix(extrinsic_w2c: np.ndarray) -> np.ndarray:
    matrix = np.asarray(extrinsic_w2c, dtype=np.float32)
    if matrix.shape == (3, 4):
        homogeneous = np.eye(4, dtype=np.float32)
        homogeneous[:3] = matrix
        return homogeneous
    if matrix.shape == (4, 4):
        return matrix
    raise ValueError(f"Expected world-to-camera extrinsic [3,4] or [4,4], got {matrix.shape}")


def world_to_agent_points(
    world_points: np.ndarray,
    extrinsic_w2c: np.ndarray,
) -> np.ndarray:
    """Transform world points into the current OpenCV camera/agent frame.

    The resulting axes follow the reconstruction convention: +x right, +y
    down and +z forward.  Keeping a current-agent frame makes the point tokens
    directly useful for egocentric action prediction.
    """

    points = np.asarray(world_points, dtype=np.float32)
    if points.shape[-1] != 3:
        raise ValueError(f"Expected points ending in XYZ, got {points.shape}")
    w2c = _as_w2c_matrix(extrinsic_w2c)
    flat = points.reshape(-1, 3)
    return (flat @ w2c[:3, :3].T + w2c[:3, 3]).reshape(points.shape)


def _colors_to_float(colors: Optional[np.ndarray], point_shape: tuple[int, ...]) -> np.ndarray:
    count = int(np.prod(point_shape[:-1]))
    if colors is None:
        return np.zeros((count, 3), dtype=np.float32)
    array = np.asarray(colors)
    if array.ndim == 4 and array.shape[1] == 3:
        array = np.transpose(array, (0, 2, 3, 1))
    if array.shape[-1] != 3 or int(np.prod(array.shape[:-1])) != count:
        raise ValueError(
            f"Color shape {array.shape} does not align with point shape {point_shape}"
        )
    array = array.reshape(-1, 3).astype(np.float32)
    if np.issubdtype(np.asarray(colors).dtype, np.integer) or float(array.max(initial=0.0)) > 1.5:
        array = array / 255.0
    return np.clip(array, 0.0, 1.0)


def _normalize_confidence(confidence: np.ndarray) -> np.ndarray:
    """Robustly preserve continuous confidence without assuming its raw scale."""

    values = np.asarray(confidence, dtype=np.float32)
    low, high = np.percentile(values, [5.0, 95.0])
    if not np.isfinite(low) or not np.isfinite(high) or high <= low + 1e-8:
        return np.ones_like(values, dtype=np.float32)
    return np.clip((values - low) / (high - low), 0.0, 1.0).astype(np.float32)


def _keep_one_point_per_voxel(
    grid_coord: np.ndarray,
    confidence: np.ndarray,
) -> np.ndarray:
    """Return indices of the highest-confidence point in every occupied voxel."""

    # Stable descending confidence makes the first occurrence in each voxel the
    # trusted representative. np.unique may reorder voxels, so sort afterwards.
    confidence_order = np.argsort(-confidence, kind="stable")
    ordered_grid = grid_coord[confidence_order]
    _, first = np.unique(ordered_grid, axis=0, return_index=True)
    selected = confidence_order[first]
    selected_grid = grid_coord[selected]
    lexicographic = np.lexsort(
        (selected_grid[:, 2], selected_grid[:, 1], selected_grid[:, 0])
    )
    return selected[lexicographic]


def prepare_ptv3_point_dict(
    *,
    world_points: np.ndarray,
    confidence: np.ndarray,
    extrinsic_w2c: np.ndarray,
    colors: Optional[np.ndarray] = None,
    config: Optional[PTV3PreprocessConfig] = None,
) -> Dict[str, Any]:
    """Create a single-scene input dictionary for detached official PTv3.

    Confidence is used twice on purpose: it removes the least reliable tail and
    remains a continuous feature for the network.  This preserves zplusm's main
    contribution instead of converting it into a hard, information-losing mask.
    """

    cfg = config or PTV3PreprocessConfig()
    cfg.validate()
    points_world = np.asarray(world_points, dtype=np.float32)
    conf = np.asarray(confidence, dtype=np.float32)
    if points_world.shape[-1] != 3 or points_world.shape[:-1] != conf.shape:
        raise ValueError(
            f"Point/confidence shapes do not agree: {points_world.shape}, {conf.shape}"
        )

    points_camera = world_to_agent_points(points_world, extrinsic_w2c).reshape(-1, 3)
    source_indices = np.arange(len(points_camera), dtype=np.int64)
    # OpenCV camera axes are x-right, y-down, z-forward. PTv3 indoor pretraining
    # uses a gravity-aligned z-up frame, so expose x-right, y-forward, z-up.
    points_agent = np.stack(
        [points_camera[:, 0], points_camera[:, 2], -points_camera[:, 1]], axis=1
    )
    colors_float = _colors_to_float(colors, points_world.shape)
    conf = conf.reshape(-1)
    radius = np.linalg.norm(points_agent, axis=1)
    finite = (
        np.isfinite(points_agent).all(axis=1)
        & np.isfinite(conf)
        & np.isfinite(colors_float).all(axis=1)
    )
    initially_valid = finite & (conf > cfg.min_confidence) & (radius <= cfg.max_range_m)
    if not initially_valid.any():
        raise ValueError("No finite, confident reconstruction points remain for PTv3")
    confidence_threshold = max(
        float(cfg.min_confidence),
        float(np.percentile(conf[initially_valid], cfg.confidence_percentile)),
    )
    valid = initially_valid & (conf >= confidence_threshold)

    points_agent = points_agent[valid]
    colors_float = colors_float[valid]
    conf = conf[valid]
    radius = radius[valid]
    source_indices = source_indices[valid]

    grid_origin = points_agent.min(axis=0)
    grid_coord = np.floor((points_agent - grid_origin) / cfg.grid_size_m).astype(np.int32)
    selected = _keep_one_point_per_voxel(grid_coord, conf)
    if len(selected) > cfg.max_points:
        _overcap = os.environ.get("NAV3R_PTV3_OVERCAP", "confidence").strip().lower()
        if _overcap == "uniform":
            # memory fix (2026-09-21): spatially uniform stride over the voxel-sorted points instead of top-confidence
            _g = grid_coord[selected]
            selected = selected[np.lexsort((_g[:, 2], _g[:, 1], _g[:, 0]))]
            top = np.linspace(0, len(selected) - 1, cfg.max_points).round().astype(np.int64)
        elif _overcap == "confidence":
            top = np.argsort(-conf[selected], kind="stable")[: cfg.max_points]
        else:
            raise ValueError(f"NAV3R_PTV3_OVERCAP must be confidence|uniform, got {_overcap}")
        selected = selected[top]
        selected_grid = grid_coord[selected]
        selected = selected[
            np.lexsort((selected_grid[:, 2], selected_grid[:, 1], selected_grid[:, 0]))
        ]

    points_agent = points_agent[selected]
    colors_float = colors_float[selected]
    conf = conf[selected]
    radius = radius[selected]
    grid_coord = grid_coord[selected]
    source_indices = source_indices[selected]
    if len(points_agent) < cfg.min_points:
        raise ValueError(
            f"Only {len(points_agent)} trusted voxels remain; at least {cfg.min_points} are required"
        )

    confidence_feature = _normalize_confidence(conf)
    height_feature = np.clip(points_agent[:, 2] / cfg.max_range_m, -1.0, 1.0)
    range_feature = np.clip(radius / cfg.max_range_m, 0.0, 1.0)
    feat = np.concatenate(
        [
            colors_float * 2.0 - 1.0,
            confidence_feature[:, None],
            height_feature[:, None],
            range_feature[:, None],
        ],
        axis=1,
    ).astype(np.float32)

    point_count = int(len(points_agent))
    return {
        "coord": points_agent.astype(np.float32),
        "grid_coord": grid_coord.astype(np.int32),
        "feat": feat,
        "batch": np.zeros(point_count, dtype=np.int64),
        "offset": np.asarray([point_count], dtype=np.int64),
        "confidence": conf.astype(np.float32),
        "confidence_feature": confidence_feature.astype(np.float32),
        # Stable indices into the caller's flattened input cloud.  Auxiliary
        # per-point observations (same-frame semantics, observation counts,
        # age) use this map after the exact same confidence/range/voxel filters;
        # they are never independently sampled or spatially realigned.
        "source_indices": source_indices.astype(np.int64),
        "metadata": {
            "schema": "nav3r-ptv3-input/v1",
            "coordinate_frame": "current_agent_metric_x_right_y_forward_z_up",
            "feature_schema": list(PTV3_FEATURE_SCHEMA),
            "input_points": int(np.prod(points_world.shape[:-1])),
            "trusted_points_before_voxelization": int(valid.sum()),
            "output_voxels": point_count,
            "confidence_threshold": confidence_threshold,
            "grid_origin_agent_m": grid_origin.astype(float).tolist(),
            "config": asdict(cfg),
        },
    }


def prepare_ptv3_from_zplusm_export(
    export_dict: Mapping[str, np.ndarray],
    *,
    current_view: int = -1,
    config: Optional[PTV3PreprocessConfig] = None,
) -> Dict[str, Any]:
    """Prepare PTv3 input from the canonical zplusm reconstruction export."""

    required = {"world_points", "world_points_conf", "images", "extrinsic"}
    missing = sorted(required.difference(export_dict))
    if missing:
        raise KeyError(f"Missing zplusm export fields: {missing}")
    extrinsics = np.asarray(export_dict["extrinsic"])
    view = int(current_view)
    if view < 0:
        view += len(extrinsics)
    if view < 0 or view >= len(extrinsics):
        raise IndexError(f"current_view {current_view} is outside {len(extrinsics)} views")
    result = prepare_ptv3_point_dict(
        world_points=np.asarray(export_dict["world_points"]),
        confidence=np.asarray(export_dict["world_points_conf"]),
        extrinsic_w2c=extrinsics[view],
        colors=np.asarray(export_dict["images"]),
        config=config,
    )
    result["metadata"]["current_view"] = view
    return result


def prepare_ptv3_from_navr1_package(
    package: Mapping[str, np.ndarray],
    *,
    current_view: int = -1,
    config: Optional[PTV3PreprocessConfig] = None,
) -> Dict[str, Any]:
    """Reuse an existing ``navr1_scene_input.npz`` produced from real zplusm.

    This avoids rerunning the expensive reconstruction merely to test a new point
    encoder.  The package stores camera-to-world poses, so the selected pose is
    inverted before the standard current-agent preprocessing is applied.
    """

    required = {
        "point_cloud_world",
        "point_colors_uint8",
        "point_confidence",
        "poses_c2w",
    }
    missing = sorted(required.difference(package))
    if missing:
        raise KeyError(f"Missing Nav-R1 scene-package fields: {missing}")
    poses = np.asarray(package["poses_c2w"], dtype=np.float32)
    view = int(current_view)
    if view < 0:
        view += len(poses)
    if view < 0 or view >= len(poses):
        raise IndexError(f"current_view {current_view} is outside {len(poses)} views")
    extrinsic_w2c = np.linalg.inv(poses[view]).astype(np.float32)
    result = prepare_ptv3_point_dict(
        world_points=np.asarray(package["point_cloud_world"]),
        confidence=np.asarray(package["point_confidence"]),
        extrinsic_w2c=extrinsic_w2c,
        colors=np.asarray(package["point_colors_uint8"]),
        config=config,
    )
    result["metadata"]["current_view"] = view
    result["metadata"]["source_schema"] = "nav3r-navr1-scene/v1"
    return result


def collate_ptv3_numpy(point_dicts: list[Mapping[str, Any]]) -> Dict[str, np.ndarray]:
    """Collate variable-size scenes while retaining the official offset contract."""

    if not point_dicts:
        raise ValueError("At least one point dictionary is required")
    counts = np.asarray([len(item["coord"]) for item in point_dicts], dtype=np.int64)
    return {
        "coord": np.concatenate([np.asarray(item["coord"]) for item in point_dicts], axis=0),
        "grid_coord": np.concatenate(
            [np.asarray(item["grid_coord"]) for item in point_dicts], axis=0
        ),
        "feat": np.concatenate([np.asarray(item["feat"]) for item in point_dicts], axis=0),
        "batch": np.repeat(np.arange(len(point_dicts), dtype=np.int64), counts),
        "offset": np.cumsum(counts, dtype=np.int64),
    }
