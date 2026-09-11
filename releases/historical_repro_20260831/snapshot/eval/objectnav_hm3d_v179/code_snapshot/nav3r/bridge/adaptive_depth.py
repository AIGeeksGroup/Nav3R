from __future__ import annotations

import math
from typing import Tuple

import torch


def resolve_adaptive_depth_bounds(
    pose0_c2w: torch.Tensor,
    pose1_c2w: torch.Tensor,
    *,
    near: float,
    far: float,
    enabled: bool,
    reference_baseline: float,
    min_scale: float,
    max_scale: float,
    lower_ratio: float = 0.0,
    upper_ratio: float = float("inf"),
) -> Tuple[float, float, float, float]:
    """Scale MVSplat depth bounds from the metric anchor-camera baseline."""
    if not (0.0 < float(near) < float(far)):
        raise ValueError(f"Expected 0 < near < far, got near={near}, far={far}")
    if reference_baseline <= 0:
        raise ValueError("reference_baseline must be positive")
    if not (0 < min_scale <= max_scale):
        raise ValueError("Expected 0 < min_scale <= max_scale")
    if not (0.0 <= lower_ratio < 1.0 < upper_ratio):
        raise ValueError("Expected 0 <= lower_ratio < 1 < upper_ratio")

    baseline_tensor = torch.linalg.norm(
        pose1_c2w[..., :3, 3].float() - pose0_c2w[..., :3, 3].float()
    )
    baseline = float(baseline_tensor.detach().cpu())
    if not bool(torch.isfinite(baseline_tensor)) or baseline <= 1e-6:
        baseline = float(reference_baseline)
    scale = 1.0
    if enabled:
        baseline_ratio = baseline / reference_baseline
        # Camera baselines are only a weak proxy for scene depth. Keep a
        # conservative deadband and adapt only clearly short/long trajectories.
        deadband_disabled = lower_ratio == 0.0 and math.isinf(upper_ratio)
        if (
            deadband_disabled
            or baseline_ratio < lower_ratio
            or baseline_ratio > upper_ratio
        ):
            scale = max(min_scale, min(max_scale, baseline_ratio))
    return float(near) * scale, float(far) * scale, baseline, scale
