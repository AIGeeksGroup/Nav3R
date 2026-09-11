import numpy as np
import pytest

from nav3r.integration.correctnav_bridge import (
    build_reviewed_correctnav_plan,
    parse_correctnav_actions,
    parse_correctnav_official_four_actions,
    review_first_action,
)


def _geometry(depth: float, confidence: float = 0.9):
    height, width = 40, 60
    points = np.zeros((height, width, 3), dtype=np.float32)
    points[..., 2] = depth
    confidence_map = np.full((height, width), confidence, dtype=np.float32)
    return points, confidence_map


def test_parse_correctnav_actions():
    text = "Final Answer: Move forward, Turn left, forward, Stop"
    assert parse_correctnav_actions(text) == [
        "MOVE_FORWARD",
        "TURN_LEFT",
        "MOVE_FORWARD",
        "STOP",
    ]


def test_parse_official_four_actions_uses_first_four_csv_fields():
    text = (
        "Final Answer: forward, Turn left then stop, turn right, Stop, forward"
    )
    assert parse_correctnav_official_four_actions(text) == [
        "MOVE_FORWARD",
        "TURN_LEFT",
        "TURN_RIGHT",
        "STOP",
    ]


def test_parse_official_four_actions_rejects_malformed_generation():
    with pytest.raises(ValueError, match="3/4 comma-separated fields"):
        parse_correctnav_official_four_actions("forward, left, stop")
    with pytest.raises(ValueError, match="field 1"):
        parse_correctnav_official_four_actions(
            "forward, unknown, turn right, stop"
        )


def test_clear_forward_is_approved():
    points, confidence = _geometry(1.25)
    review = review_first_action(["MOVE_FORWARD"], points, confidence)
    assert review["approved_action"] == "MOVE_FORWARD"
    assert not review["overridden"]


def test_close_obstacle_blocks_forward():
    points, confidence = _geometry(0.30)
    review = review_first_action(["MOVE_FORWARD", "TURN_LEFT"], points, confidence)
    assert review["approved_action"] == "STOP"
    assert review["overridden"]
    assert review["decision"] == "blocked_forward_insufficient_clearance"
    assert review["deferred_unexecuted_actions"] == ["TURN_LEFT"]


def test_unreliable_geometry_fails_closed_for_forward():
    points, confidence = _geometry(2.0, confidence=0.0)
    review = review_first_action(["MOVE_FORWARD"], points, confidence)
    assert review["approved_action"] == "STOP"
    assert review["decision"] == "blocked_forward_unreliable_geometry"


def test_non_forward_action_is_not_replaced():
    points, confidence = _geometry(0.1, confidence=0.0)
    plan = build_reviewed_correctnav_plan(
        model_text="Final Answer: Turn right, Move forward",
        instruction="turn at the door",
        current_points_camera=points,
        current_confidence=confidence,
    )
    assert plan["approved_action"] == "TURN_RIGHT"
    assert plan["is_correctnav_policy_output"]
