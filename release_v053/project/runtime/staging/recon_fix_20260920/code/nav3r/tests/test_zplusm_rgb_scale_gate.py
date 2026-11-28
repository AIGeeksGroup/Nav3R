from __future__ import annotations

import numpy as np

from scripts.estimate_zplusm_rgb_depth_scales import (
    apply_scene_scale_reliability_gate,
)


def _gate(scales: list[float], accepted: int = 619):
    return apply_scene_scale_reliability_gate(
        np.asarray(scales, dtype=np.float64),
        total_accepted_matches=accepted,
        minimum_total_accepted_matches=128,
        minimum_reliable_scene_scale=0.85,
        maximum_reliable_scene_scale=1.15,
    )


def test_reliable_modest_refinement_is_applied() -> None:
    estimated = [0.90, 0.92, 0.94, 0.93]
    scales, decision = _gate(estimated)
    np.testing.assert_allclose(scales, estimated)
    assert decision["status"] == "applied"
    assert decision["applied"] is True
    assert decision["reasons"] == []


def test_p53_like_over_scale_falls_back_to_camera_scale() -> None:
    scales, decision = _gate([1.17, 1.19, 1.22, 1.24])
    np.testing.assert_allclose(scales, np.ones(4))
    assert decision["status"] == "fallback_global_camera_scale"
    assert decision["applied"] is False
    assert "scene_scale_above_reliable_range" in decision["reasons"]


def test_too_few_matches_falls_back_even_when_scale_is_near_one() -> None:
    scales, decision = _gate([0.98, 1.00, 1.02], accepted=64)
    np.testing.assert_allclose(scales, np.ones(3))
    assert decision["applied"] is False
    assert "insufficient_total_accepted_matches" in decision["reasons"]
