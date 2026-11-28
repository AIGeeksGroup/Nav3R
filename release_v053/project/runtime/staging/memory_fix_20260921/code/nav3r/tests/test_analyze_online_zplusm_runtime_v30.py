from __future__ import annotations

from scripts.analyze_online_zplusm_runtime_v30 import (
    reconstruction_quality_gates,
)


def gates(accepted: int, rejected: int):
    return reconstruction_quality_gates(
        episode_rows=[{"accepted_update_count": accepted}],
        trusted=[128.0],
        median_error=[0.10],
        p90_error=[0.20],
        accepted_count=accepted,
        rejected_count=rejected,
    )


def test_zplusm_quality_requires_predeclared_ninety_percent_acceptance() -> None:
    rate, result = gates(89, 11)
    assert rate == 0.89
    assert result["accepted_update_rate_ge_0_90"] is False


def test_zplusm_quality_accepts_exactly_ninety_percent() -> None:
    rate, result = gates(90, 10)
    assert rate == 0.90
    assert all(result.values())
