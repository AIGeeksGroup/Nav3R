from __future__ import annotations

from scripts.audit_objectnav_v26_ggf_chain import (
    expected_habitat_metric,
    expected_mtu3d_metric,
    parse_indices,
)


def record(*, stop: bool, dtg: float) -> dict[str, float | bool]:
    return {
        "stop_called": stop,
        "final_dtg_m": dtg,
        "initial_dtg_m": 4.0,
        "path_length_m": 8.0,
    }


def test_habitat_010m_requires_stop_and_uses_strict_threshold() -> None:
    assert expected_habitat_metric(record(stop=False, dtg=0.05), 0.10) == (
        0.0,
        0.0,
    )
    assert expected_habitat_metric(record(stop=True, dtg=0.10), 0.10) == (
        0.0,
        0.0,
    )
    assert expected_habitat_metric(record(stop=True, dtg=0.099), 0.10) == (
        1.0,
        0.5,
    )


def test_mtu3d_025m_does_not_require_stop_and_is_inclusive() -> None:
    assert expected_mtu3d_metric(record(stop=False, dtg=0.25), 0.25) == (
        1.0,
        0.5,
    )
    assert expected_mtu3d_metric(record(stop=True, dtg=0.251), 0.25) == (
        0.0,
        0.0,
    )


def test_audit_indices_accept_inclusive_ranges() -> None:
    assert parse_indices("0,2-4,6", 7) == [0, 2, 3, 4, 6]
