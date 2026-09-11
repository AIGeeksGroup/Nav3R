import copy

import pytest

from scripts.audit_objectnav_baseline_runtime_sanity_v65 import (
    longest_unit_step_decision_burst,
    summarize_record,
)


def _record() -> dict:
    return {
        "identity_sha256": "a" * 64,
        "scene_id": "train_scene",
        "episode_id": "1",
        "steps": 20,
        "path_length_m": 1.0,
        "success_010m": 0.0,
        "success_025m": 0.0,
        "final_dtg_m": 5.0,
        "decision_trace": [
            {"step": 12, "decision_reason": "initial_navigation_decision"},
            {"step": 17, "decision_reason": "frontier_terminal_reached"},
        ],
        "action_trace": [
            *[
                {"step": step, "phase": "initial_scan", "action": "TURN_LEFT"}
                for step in range(12)
            ],
            {
                "step": 12,
                "phase": "navigation",
                "action": "MOVE_FORWARD",
                "planner_follower_error": None,
            },
            *[
                {
                    "step": step,
                    "phase": "navigation",
                    "action": "TURN_LEFT",
                    "planner_follower_error": None,
                }
                for step in range(13, 20)
            ],
        ],
    }


def test_summary_ignores_failed_task_outcome_when_runtime_is_normal() -> None:
    summary = summarize_record(_record())
    assert summary["decision_count"] == 2
    assert summary["move_forward_action_count"] == 1
    assert summary["outcomes_excluded_from_gate"]["success_010m"] == 0.0


def test_unit_step_burst_detects_redecision_storm() -> None:
    decisions = [
        {"step": step, "decision_reason": "greedy_geodesic_follower_failure"}
        for step in range(12, 40)
    ]
    assert longest_unit_step_decision_burst(decisions) == len(decisions)


def test_summary_exposes_ggf_failure_rate() -> None:
    record = copy.deepcopy(_record())
    for action in record["action_trace"][12:]:
        action["planner_follower_error"] = "GreedyFollowerError"
    summary = summarize_record(record)
    assert summary["ggf_follower_error_action_rate"] == pytest.approx(1.0)
