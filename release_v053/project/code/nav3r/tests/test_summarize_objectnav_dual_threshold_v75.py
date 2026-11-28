from __future__ import annotations

from scripts.summarize_objectnav_dual_threshold_v75 import summarize


def _row(success_010: int, success_025: int) -> dict:
    return {
        "success_010m": success_010,
        "spl_010m": 0.5 * success_010,
        "success_025m": success_025,
        "spl_025m": 0.5 * success_025,
        "soft_spl": 0.25,
        "initial_dtg_m": 5.0,
        "final_dtg_m": 1.0,
        "path_length_m": 4.0,
        "steps": 20,
        "collision_per_action_rate": 0.1,
        "collision_per_forward_rate": 0.2,
        "runtime_seconds": 3.0,
        "stop_called": True,
        "collisions": 2,
    }


def test_v75_keeps_strict_and_mtu3d_aligned_success_separate() -> None:
    result = summarize([_row(0, 1), _row(1, 1)])
    assert result["success_010m"] == 0.5
    assert result["success_025m"] == 1.0
    assert result["success_010m_count"] == 1
    assert result["success_025m_count"] == 2
    assert result["dtg_reduction_m"] == 4.0
