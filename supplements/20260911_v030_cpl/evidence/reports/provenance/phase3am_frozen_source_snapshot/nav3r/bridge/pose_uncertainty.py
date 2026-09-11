from __future__ import annotations

import math
from typing import Tuple


def uncertainty_aware_hint_gate(
    base_gate: float,
    *,
    translation_std: float,
    rotation_std_deg: float,
    translation_reference: float = 0.02,
    rotation_reference_deg: float = 1.0,
    attenuation_strength: float = 0.25,
    min_scale: float = 0.2,
) -> Tuple[float, float]:
    """Attenuate geometric hints when upstream pose covariance is high.

    The policy leaves clean-pose inference unchanged and smoothly approaches a
    Stream3R-only fallback as uncertainty grows. Standard deviations should come
    from SLAM/odometry covariance; the eval CLI can inject known synthetic noise.
    """
    if translation_std < 0 or rotation_std_deg < 0:
        raise ValueError("Pose uncertainty must be non-negative")
    if translation_reference <= 0 or rotation_reference_deg <= 0:
        raise ValueError("Pose uncertainty references must be positive")
    if attenuation_strength < 0:
        raise ValueError("attenuation_strength must be non-negative")
    if not 0.0 <= min_scale <= 1.0:
        raise ValueError("min_scale must be in [0,1]")

    normalized_energy = (
        (translation_std / translation_reference) ** 2
        + (rotation_std_deg / rotation_reference_deg) ** 2
    )
    scale = max(min_scale, math.exp(-attenuation_strength * normalized_energy))
    return float(base_gate) * scale, scale
