#!/usr/bin/env python3
"""Fail-closed implementation audit for the v185 reconstruction scheduler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]


def schedule_audit(records: list[dict[str, Any]], expected_mode: str) -> dict[str, int]:
    counts = {
        "navigation_rows": 0,
        "requested": 0,
        "deferred": 0,
        "translation_requests": 0,
        "request_response_mismatches": 0,
        "invalid_translation_requests": 0,
        "discarded_deferred_views": 0,
        "target_or_label_dependencies": 0,
    }
    for record in records:
        for action in record.get("action_trace") or []:
            if action.get("phase") != "navigation":
                continue
            counts["navigation_rows"] += 1
            schedule = action.get("navigation_point_update_schedule") or {}
            if schedule.get("mode") != expected_mode:
                raise RuntimeError("unexpected/missing navigation update mode")
            requested = schedule.get("request_update") is True
            responded = action.get("navigation_point_update") is not None
            counts["requested"] += int(requested)
            counts["request_response_mismatches"] += int(requested != responded)
            counts["deferred"] += int(
                schedule.get("reason") == "deferred_until_translation"
            )
            if schedule.get("reason") == "translation_available":
                counts["translation_requests"] += 1
                counts["invalid_translation_requests"] += int(
                    schedule.get("preceding_action") != "MOVE_FORWARD"
                    or float(schedule.get("preceding_displacement_m", 0.0))
                    < float(schedule.get("minimum_translation_m", 0.05))
                )
            if schedule.get("reason") == "deferred_until_translation":
                counts["discarded_deferred_views"] += int(
                    schedule.get("deferred_view_retained_in_history") is not True
                )
            counts["target_or_label_dependencies"] += int(
                schedule.get("uses_goal_category") is not False
                or schedule.get("uses_goal_coordinates") is not False
                or schedule.get("uses_teacher_label") is not False
                or schedule.get("uses_episode_outcome") is not False
            )
    return counts


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = {
        str(row["identity_sha256"])
        for row in json.loads(args.selection.read_text(encoding="utf-8"))[
            "episodes"
        ][:2]
    }
    names = ("historical_correct", "deferred_correct", "deferred_coordinate")
    arms = {name: rows(args.root / name) for name in names}
    pairing = all(
        len(arm) == 2
        and {str(row["identity_sha256"]) for row in arm} == expected
        and all(row.get("status") == "complete" for row in arm)
        for arm in arms.values()
    )
    historical = schedule_audit(arms["historical_correct"], "every_observation")
    deferred = {
        name: schedule_audit(arms[name], "defer_until_translation")
        for name in ("deferred_correct", "deferred_coordinate")
    }
    zero_total = zero_exact = decision_total = decision_exact = 0
    coordinate_total = coordinate_strong = 0
    for row in arms["deferred_correct"]:
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            shared = details.get("shared_counterfactual_audit_v152") or {}
            zero_total += 1
            zero_exact += int(shared.get("strict_zero_identity_passed") is True)
            v183 = details.get("v183_active_class_safe_audit") or {}
            decision_total += 1
            decision_exact += int(
                v183.get("decision_logits_exact_frozen_baseline") is True
            )
    for row in arms["deferred_coordinate"]:
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            control = details.get("pre_ptv3_coordinate_control") or {}
            coordinate_total += 1
            coordinate_strong += int(
                float(control.get("coordinate_changed_fraction", 0.0)) >= 0.99
                and float(control.get("grid_coordinate_changed_fraction", 0.0))
                >= 0.99
                and control.get("input_feature_tensor_exact") is True
                and control.get("ptv3_reencoded_after_intervention") is True
            )
            v183 = details.get("v183_active_class_safe_audit") or {}
            decision_total += 1
            decision_exact += int(
                v183.get("decision_logits_exact_frozen_baseline") is True
            )
    deferred_rows = list(deferred.values())
    checks = {
        "paired_complete": pairing,
        "historical_requests_present": historical["requested"] > 0,
        "deferred_turns_exercised": all(row["deferred"] > 0 for row in deferred_rows),
        "translation_requests_exercised": all(
            row["translation_requests"] > 0 for row in deferred_rows
        ),
        "request_response_exact": historical["request_response_mismatches"] == 0
        and all(row["request_response_mismatches"] == 0 for row in deferred_rows),
        "translation_rule_exact": all(
            row["invalid_translation_requests"] == 0 for row in deferred_rows
        ),
        "deferred_views_retained": all(
            row["discarded_deferred_views"] == 0 for row in deferred_rows
        ),
        "scheduler_target_independent": historical["target_or_label_dependencies"] == 0
        and all(row["target_or_label_dependencies"] == 0 for row in deferred_rows),
        "same_state_zero_exact": zero_total > 0 and zero_total == zero_exact,
        "coordinate_control_strong": (
            coordinate_total > 0 and coordinate_total == coordinate_strong
        ),
        "decision_logits_exact": decision_total > 0 and decision_total == decision_exact,
    }
    output = {
        "schema": "nav3r-objectnav-v185-scheduler-smoke-audit/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "historical_schedule": historical,
        "deferred_schedules": deferred,
        "same_state_zero": {"total": zero_total, "exact": zero_exact},
        "coordinate": {"total": coordinate_total, "strong": coordinate_strong},
        "decision_logits": {"total": decision_total, "exact": decision_exact},
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if output["status"] != "passed":
        raise RuntimeError(f"v185 scheduler smoke failed: {checks}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
