import pytest

from nav3r.navigation.objectnav_online import (
    zplusm_navigation_update_schedule,
)


def schedule(**overrides):
    values = {
        "enabled": True,
        "mode": "defer_until_translation",
        "first_navigation_iteration": False,
        "history_views": 8,
        "reconstruction_window_views": 2,
        "preceding_action": "MOVE_FORWARD",
        "preceding_displacement_m": 0.25,
        "minimum_translation_m": 0.05,
    }
    values.update(overrides)
    return zplusm_navigation_update_schedule(**values)


def test_deferred_turn_view_is_retained_but_does_not_trigger_reconstruction():
    result = schedule(
        preceding_action="TURN_LEFT",
        preceding_displacement_m=0.0,
    )
    assert result["request_update"] is False
    assert result["reason"] == "deferred_until_translation"
    assert result["deferred_view_retained_in_history"] is True
    assert result["uses_goal_category"] is False
    assert result["uses_goal_coordinates"] is False
    assert result["uses_teacher_label"] is False
    assert result["uses_episode_outcome"] is False


def test_successful_forward_translation_triggers_reconstruction():
    result = schedule()
    assert result["request_update"] is True
    assert result["commit_point_map"] is True
    assert result["reason"] == "translation_available"


def test_collided_forward_without_translation_is_deferred():
    result = schedule(preceding_displacement_m=0.0)
    assert result["request_update"] is False
    assert result["reason"] == "deferred_until_translation"


def test_historical_every_observation_mode_remains_exact_default_behavior():
    result = schedule(
        mode="every_observation",
        preceding_action="TURN_RIGHT",
        preceding_displacement_m=0.0,
    )
    assert result["request_update"] is True
    assert result["commit_point_map"] is True
    assert result["reason"] == "every_observation"


def test_commit_deferred_mode_advances_turn_state_without_changing_point_map():
    result = schedule(
        mode="defer_commit_until_translation",
        preceding_action="TURN_RIGHT",
        preceding_displacement_m=0.0,
    )
    assert result["request_update"] is True
    assert result["commit_point_map"] is False
    assert result["reason"] == "stream_state_advance_without_map_commit"


def test_commit_deferred_mode_commits_after_translation():
    result = schedule(mode="defer_commit_until_translation")
    assert result["request_update"] is True
    assert result["commit_point_map"] is True
    assert result["reason"] == "translation_available"


def test_first_navigation_iteration_uses_completed_initial_scan_map():
    result = schedule(first_navigation_iteration=True)
    assert result["request_update"] is False
    assert result["reason"] == "first_navigation_iteration_uses_initial_scan_map"


def test_disabled_point_arm_never_requests_update():
    result = schedule(enabled=False)
    assert result["request_update"] is False
    assert result["reason"] == "point_arm_disabled"


@pytest.mark.parametrize(
    "overrides",
    [
        {"mode": "unknown"},
        {"preceding_displacement_m": -1.0},
        {"minimum_translation_m": 0.0},
        {"history_views": -1},
        {"reconstruction_window_views": 1},
    ],
)
def test_invalid_schedule_inputs_fail_closed(overrides):
    with pytest.raises(ValueError):
        schedule(**overrides)
