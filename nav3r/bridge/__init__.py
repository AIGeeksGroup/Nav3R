"""Geometric bridge utilities for Nav3R."""

from .geometry import (
    build_sparse_points_from_depth,
    project_points_world,
    rasterize_sparse_depth,
    scale_intrinsics,
    unproject_depth_to_world,
)
from .hints import build_depth_hints_from_sparse_points_batch
from .mvsplat_bridge import MVSplatPriorBridge

__all__ = [
    "build_sparse_points_from_depth",
    "project_points_world",
    "rasterize_sparse_depth",
    "scale_intrinsics",
    "unproject_depth_to_world",
    "build_depth_hints_from_sparse_points_batch",
    "MVSplatPriorBridge",
]
