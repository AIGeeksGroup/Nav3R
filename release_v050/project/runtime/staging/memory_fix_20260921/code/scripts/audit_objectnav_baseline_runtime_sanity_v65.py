#!/usr/bin/env python3
"""Fail closed on controller pathologies before any point-model rollout.

This audit deliberately ignores ObjectNav success, distance-to-goal, and all
teacher labels.  It only checks whether the shared MTU3D + Habitat GGF control
chain behaves like a navigator instead of entering a re-decision/turn storm.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        require(path.is_file(), f"missing record file: {path}")
        with path.open("r", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def longest_unit_step_decision_burst(decisions: list[dict[str, Any]]) -> int:
    """Longest run of high-level decisions made on consecutive sim steps."""

    if not decisions:
        return 0
    steps = [int(row["step"]) for row in decisions]
    longest = current = 1
    for previous, value in zip(steps, steps[1:]):
        if value - previous <= 1:
            current += 1
            longest = max(longest, current)
        else:
            current = 1
    return longest


def summarize_record(record: dict[str, Any]) -> dict[str, Any]:
    actions = list(record.get("action_trace") or [])
    decisions = list(record.get("decision_trace") or [])
    navigation = [row for row in actions if row.get("phase") == "navigation"]
    forward = [row for row in navigation if row.get("action") == "MOVE_FORWARD"]
    follower_errors = [
        row for row in navigation if row.get("planner_follower_error") is not None
    ]
    ggf_redecisions = [
        row
        for row in decisions
        if row.get("decision_reason") == "greedy_geodesic_follower_failure"
    ]
    return {
        "identity_sha256": str(record.get("identity_sha256")),
        "scene_id": str(record.get("scene_id")),
        "episode_id": str(record.get("episode_id")),
        "steps": int(record.get("steps", len(actions))),
        "navigation_action_count": len(navigation),
        "decision_count": len(decisions),
        "decision_density_per_navigation_action": (
            len(decisions) / max(len(navigation), 1)
        ),
        "ggf_failure_redecision_count": len(ggf_redecisions),
        "ggf_follower_error_action_count": len(follower_errors),
        "ggf_follower_error_action_rate": (
            len(follower_errors) / max(len(navigation), 1)
        ),
        "longest_unit_step_decision_burst": longest_unit_step_decision_burst(
            decisions
        ),
        "move_forward_action_count": len(forward),
        "path_length_m": float(record.get("path_length_m", 0.0)),
        # Descriptive only: these outcome fields are never used by the gate.
        "outcomes_excluded_from_gate": {
            "success_010m": record.get("success_010m"),
            "success_025m": record.get("success_025m"),
            "final_dtg_m": record.get("final_dtg_m"),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-episode-count", type=int, default=2)
    parser.add_argument("--maximum-decision-count", type=int, default=100)
    parser.add_argument("--maximum-decision-density", type=float, default=0.25)
    parser.add_argument("--maximum-ggf-error-rate", type=float, default=0.20)
    parser.add_argument("--maximum-unit-step-decision-burst", type=int, default=12)
    parser.add_argument("--minimum-forward-actions", type=int, default=1)
    parser.add_argument("--minimum-path-length-m", type=float, default=0.25)
    args = parser.parse_args()

    records = read_jsonl(args.record)
    require(
        len(records) == args.expected_episode_count,
        f"record count {len(records)} != {args.expected_episode_count}",
    )
    identities = [str(row.get("identity_sha256")) for row in records]
    require(len(set(identities)) == len(identities), "duplicate episode identity")
    summaries = [summarize_record(record) for record in records]
    checks: dict[str, bool] = {
        "every_episode_has_navigation_actions": all(
            row["navigation_action_count"] > 0 for row in summaries
        ),
        "decision_count_below_storm_limit": all(
            row["decision_count"] <= args.maximum_decision_count
            for row in summaries
        ),
        "decision_density_below_storm_limit": all(
            row["decision_density_per_navigation_action"]
            <= args.maximum_decision_density
            for row in summaries
        ),
        "ggf_error_rate_below_storm_limit": all(
            row["ggf_follower_error_action_rate"] <= args.maximum_ggf_error_rate
            for row in summaries
        ),
        "no_unit_step_redecision_storm": all(
            row["longest_unit_step_decision_burst"]
            <= args.maximum_unit_step_decision_burst
            for row in summaries
        ),
        "every_episode_attempts_forward_motion": all(
            row["move_forward_action_count"] >= args.minimum_forward_actions
            for row in summaries
        ),
        "every_episode_has_nontrivial_displacement": all(
            row["path_length_m"] >= args.minimum_path_length_m
            for row in summaries
        ),
    }
    report = {
        "schema": "nav3r-objectnav-baseline-runtime-sanity/v65",
        "status": "pass" if all(checks.values()) else "fail",
        "gate_is_independent_of_objectnav_outcomes": True,
        "gate_uses_success_or_distance_to_goal": False,
        "gate_uses_teacher_labels": False,
        "thresholds": {
            "expected_episode_count": args.expected_episode_count,
            "maximum_decision_count": args.maximum_decision_count,
            "maximum_decision_density": args.maximum_decision_density,
            "maximum_ggf_error_rate": args.maximum_ggf_error_rate,
            "maximum_unit_step_decision_burst": (
                args.maximum_unit_step_decision_burst
            ),
            "minimum_forward_actions": args.minimum_forward_actions,
            "minimum_path_length_m": args.minimum_path_length_m,
        },
        "checks": checks,
        "records": summaries,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    require(report["status"] == "pass", "baseline runtime sanity gate failed")


if __name__ == "__main__":
    main()
