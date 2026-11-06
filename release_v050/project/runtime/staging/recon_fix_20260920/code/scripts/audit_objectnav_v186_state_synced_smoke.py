#!/usr/bin/env python3
"""Fail-closed audit for state-synchronized, translation-only map commits."""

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
        "request_response_mismatches": 0,
        "translation_commits": 0,
        "invalid_translation_commits": 0,
        "state_advances": 0,
        "state_advance_skips": 0,
        "state_advance_contract_failures": 0,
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
            response = action.get("navigation_point_update")
            responded = response is not None
            counts["requested"] += int(requested)
            counts["request_response_mismatches"] += int(requested != responded)
            counts["target_or_label_dependencies"] += int(
                schedule.get("uses_goal_category") is not False
                or schedule.get("uses_goal_coordinates") is not False
                or schedule.get("uses_teacher_label") is not False
                or schedule.get("uses_episode_outcome") is not False
            )
            if not responded:
                continue
            runtime = (response or {}).get("zplusm_runtime") or {}
            commit = schedule.get("commit_point_map") is True
            counts["translation_commits"] += int(commit)
            if commit:
                counts["invalid_translation_commits"] += int(
                    schedule.get("reason") != "translation_available"
                    or schedule.get("preceding_action") != "MOVE_FORWARD"
                    or float(schedule.get("preceding_displacement_m", 0.0))
                    < float(schedule.get("minimum_translation_m", 0.05))
                    or response.get("point_map_commit_requested") is not True
                    or runtime.get("point_map_commit_requested") is not True
                )
                continue
            if schedule.get("reason") == "stream_state_advance_without_map_commit":
                skipped = runtime.get("zplusm_update_skipped_reason") in {
                    "strict_duplicate_static_sensor_pose",
                    "insufficient_valid_rgbd_depth_for_metric_update",
                }
                counts["state_advance_skips"] += int(skipped)
                counts["state_advances"] += int(not skipped)
                if skipped:
                    counts["state_advance_contract_failures"] += int(
                        response.get("point_map_commit_requested") is not False
                        or runtime.get("point_map_commit_requested") is not False
                        or runtime.get("zplusm_update_accepted") is not None
                        or runtime.get("point_update_accepted") is not None
                        or runtime.get("zplusm_stream_state_advance_requested") is not False
                        or runtime.get("point_map_unchanged_exact") is not True
                    )
                    continue
                counts["state_advance_contract_failures"] += int(
                    response.get("point_map_commit_requested") is not False
                    or runtime.get("point_map_commit_requested") is not False
                    or runtime.get("zplusm_update_accepted") is not None
                    or runtime.get("point_update_accepted") is not None
                    or runtime.get("zplusm_stream_state_advance_requested") is not True
                    or not isinstance(
                        runtime.get("zplusm_stream_state_advance_accepted"), bool
                    )
                    or runtime.get("point_map_unchanged_exact") is not True
                    or runtime.get("cumulative_step_before")
                    != runtime.get("cumulative_step_after")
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
        for row in json.loads(args.selection.read_text(encoding="utf-8"))["episodes"][:2]
    }
    names = (
        "historical_correct",
        "state_synced_correct",
        "state_synced_coordinate",
    )
    arms = {name: rows(args.root / name) for name in names}
    pairing = all(
        len(arm) == 2
        and {str(row["identity_sha256"]) for row in arm} == expected
        and all(row.get("status") == "complete" for row in arm)
        for arm in arms.values()
    )
    historical = schedule_audit(arms["historical_correct"], "every_observation")
    synchronized = {
        name: schedule_audit(arms[name], "defer_commit_until_translation")
        for name in ("state_synced_correct", "state_synced_coordinate")
    }
    zero_total = zero_exact = decision_total = decision_exact = 0
    coordinate_total = coordinate_strong = 0
    for row in arms["state_synced_correct"]:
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
    for row in arms["state_synced_coordinate"]:
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            control = details.get("pre_ptv3_coordinate_control") or {}
            coordinate_total += 1
            coordinate_strong += int(
                float(control.get("coordinate_changed_fraction", 0.0)) >= 0.99
                and float(control.get("grid_coordinate_changed_fraction", 0.0)) >= 0.99
                and control.get("input_feature_tensor_exact") is True
                and control.get("ptv3_reencoded_after_intervention") is True
            )
            v183 = details.get("v183_active_class_safe_audit") or {}
            decision_total += 1
            decision_exact += int(
                v183.get("decision_logits_exact_frozen_baseline") is True
            )
    synced_rows = list(synchronized.values())
    checks = {
        "paired_complete": pairing,
        "historical_requests_present": historical["requested"] > 0,
        "state_advances_exercised": all(row["state_advances"] > 0 for row in synced_rows),
        "translation_commits_exercised": all(
            row["translation_commits"] > 0 for row in synced_rows
        ),
        "request_response_exact": historical["request_response_mismatches"] == 0
        and all(row["request_response_mismatches"] == 0 for row in synced_rows),
        "translation_rule_exact": all(
            row["invalid_translation_commits"] == 0 for row in synced_rows
        ),
        "state_advance_contract_exact": all(
            row["state_advance_contract_failures"] == 0 for row in synced_rows
        ),
        "scheduler_target_independent": historical["target_or_label_dependencies"] == 0
        and all(row["target_or_label_dependencies"] == 0 for row in synced_rows),
        "same_state_zero_exact": zero_total > 0 and zero_total == zero_exact,
        "coordinate_control_strong": coordinate_total > 0
        and coordinate_total == coordinate_strong,
        "decision_logits_exact": decision_total > 0 and decision_total == decision_exact,
    }
    output = {
        "schema": "nav3r-objectnav-v186-state-synced-smoke-audit/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "historical_schedule": historical,
        "state_synced_schedules": synchronized,
        "same_state_zero": {"total": zero_total, "exact": zero_exact},
        "coordinate": {"total": coordinate_total, "strong": coordinate_strong},
        "decision_logits": {"total": decision_total, "exact": decision_exact},
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if output["status"] != "passed":
        raise RuntimeError(f"v186 state-synced smoke failed: {checks}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
