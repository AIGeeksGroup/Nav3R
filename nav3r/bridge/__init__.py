"""Geometric bridge utilities for Nav3R."""

from .geometry import (
    build_sparse_points_from_depth,
    project_points_world,
    rasterize_sparse_depth,
    scale_intrinsics,
    unproject_depth_to_world,
)
from .hints import build_depth_hints_from_sparse_points_batch
from .adaptive_depth import resolve_adaptive_depth_bounds
from .pose_noise import perturb_camera_poses
from .pose_uncertainty import uncertainty_aware_hint_gate


def __getattr__(name):
    # Keep CPU-only geometry utilities importable without MVSplat's optional deps.
    if name == "MVSplatPriorBridge":
        from .mvsplat_bridge import MVSplatPriorBridge

        return MVSplatPriorBridge
    raise AttributeError(name)

__all__ = [
    "build_sparse_points_from_depth",
    "project_points_world",
    "rasterize_sparse_depth",
    "scale_intrinsics",
    "unproject_depth_to_world",
    "build_depth_hints_from_sparse_points_batch",
    "MVSplatPriorBridge",
    "resolve_adaptive_depth_bounds",
    "perturb_camera_poses",
    "uncertainty_aware_hint_gate",
]
