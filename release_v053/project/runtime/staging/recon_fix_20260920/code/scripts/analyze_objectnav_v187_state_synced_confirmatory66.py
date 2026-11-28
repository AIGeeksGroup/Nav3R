#!/usr/bin/env python3
"""Analyze the preregistered identity-fresh v187 ObjectNav main-effect panel."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np

from analyze_objectnav_v185_scheduler_dev24 import METRICS, index_rows, read_rows, summary


EXPECTED = 66


def scene_bootstrap(
    pairs: list[dict[str, Any]], metric: str, *, seed: int, samples: int = 100_000
) -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        value = float(pair["correct"][metric]) - float(pair["baseline"][metric])
        if metric in {"final_dtg_m", "collision_per_action_rate"}:
            value = -value
        grouped[str(pair["scene_id"])].append(value)
    scene_values = np.asarray(
        [mean(values) for _, values in sorted(grouped.items())], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(scene_values), size=(samples, len(scene_values)))
    return [float(value) for value in np.percentile(scene_values[sampled].mean(axis=1), [2.5, 97.5])]


def audit_state_synced_schedule(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    attempted = accepted = state_advance = state_advance_accepted = 0
    initial_attempted = initial_accepted = 0
    navigation_attempted = navigation_accepted = 0
    translation_commits = request_mismatch = invalid_translation = 0
    state_contract_failure = target_dependency = 0
    zero_total = zero_exact = decision_total = decision_exact = point_accepted = 0
    for row in rows.values():
        if row.get("zplusm_navigation_update_schedule") != "defer_commit_until_translation":
            raise RuntimeError("v187 correct record did not preserve scheduler mode")
        for action in row.get("action_trace") or []:
            response = (
                action.get("scan_update")
                if action.get("phase") == "initial_scan"
                else action.get("navigation_point_update")
            ) or {}
            runtime = response.get("zplusm_runtime") or {}
            flag = runtime.get("zplusm_update_accepted")
            if flag is not None:
                attempted += 1
                accepted += int(bool(flag))
                if action.get("phase") == "initial_scan":
                    initial_attempted += 1
                    initial_accepted += int(bool(flag))
                else:
                    navigation_attempted += 1
                    navigation_accepted += int(bool(flag))
            if action.get("phase") != "navigation":
                continue
            schedule = action.get("navigation_point_update_schedule") or {}
            if schedule.get("mode") != "defer_commit_until_translation":
                raise RuntimeError("v187 navigation schedule trace is missing")
            requested = schedule.get("request_update") is True
            request_mismatch += int(requested != bool(response))
            target_dependency += int(
                schedule.get("uses_goal_category") is not False
                or schedule.get("uses_goal_coordinates") is not False
                or schedule.get("uses_teacher_label") is not False
                or schedule.get("uses_episode_outcome") is not False
                or schedule.get("deferred_view_retained_in_history") is not True
            )
            if schedule.get("commit_point_map") is True:
                translation_commits += 1
                invalid_translation += int(
                    schedule.get("reason") != "translation_available"
                    or schedule.get("preceding_action") != "MOVE_FORWARD"
                    or float(schedule.get("preceding_displacement_m", 0.0))
                    < float(schedule.get("minimum_translation_m", 0.05))
                    or response.get("point_map_commit_requested") is not True
                    or runtime.get("point_map_commit_requested") is not True
                )
            elif schedule.get("reason") == "stream_state_advance_without_map_commit":
                skipped = runtime.get("zplusm_update_skipped_reason") in {
                    "strict_duplicate_static_sensor_pose",
                    "insufficient_valid_rgbd_depth_for_metric_update",
                }
                if not skipped:
                    state_advance += 1
                    state_advance_accepted += int(
                        runtime.get("zplusm_stream_state_advance_accepted") is True
                    )
                state_contract_failure += int(
                    response.get("point_map_commit_requested") is not False
                    or runtime.get("point_map_commit_requested") is not False
                    or runtime.get("zplusm_update_accepted") is not None
                    or runtime.get("point_update_accepted") is not None
                    or runtime.get("point_map_unchanged_exact") is not True
                )
                if not skipped:
                    state_contract_failure += int(
                        runtime.get("zplusm_stream_state_advance_requested") is not True
                        or not isinstance(runtime.get("zplusm_stream_state_advance_accepted"), bool)
                        or runtime.get("cumulative_step_before") != runtime.get("cumulative_step_after")
                    )
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            shared = details.get("shared_counterfactual_audit_v152") or {}
            zero_total += 1
            zero_exact += int(shared.get("strict_zero_identity_passed") is True)
            safety = details.get("v183_active_class_safe_audit") or {}
            decision_total += 1
            decision_exact += int(safety.get("decision_logits_exact_frozen_baseline") is True)
            point_accepted += int(safety.get("accept_point_branch") is True)
    return {
        "accepted_map_commits": accepted,
        "attempted_map_commits": attempted,
        "map_commit_acceptance_rate": accepted / max(attempted, 1),
        "initial_scan_accepted_map_commits": initial_accepted,
        "initial_scan_attempted_map_commits": initial_attempted,
        "initial_scan_map_commit_acceptance_rate": initial_accepted / max(initial_attempted, 1),
        "navigation_translation_accepted_map_commits": navigation_accepted,
        "navigation_translation_attempted_map_commits": navigation_attempted,
        "navigation_translation_map_commit_acceptance_rate": navigation_accepted / max(navigation_attempted, 1),
        "state_advance_attempts": state_advance,
        "state_advance_quality_accepted": state_advance_accepted,
        "translation_commit_requests": translation_commits,
        "request_mismatch": request_mismatch,
        "invalid_translation": invalid_translation,
        "state_contract_failure": state_contract_failure,
        "target_dependency": target_dependency,
        "same_state_zero_total": zero_total,
        "same_state_zero_exact": zero_exact,
        "decision_total": decision_total,
        "decision_exact": decision_exact,
        "point_accepted": point_accepted,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        selection.get("schema") == "nav3r-hm3d-objectnav-selection/v187-identity-fresh66"
        and selection.get("split") == "val"
        and selection.get("episode_count") == EXPECTED
        and selection.get("navigation_metrics_read_or_used") is False
        and selection.get("navigation_metric_fields_copied_to_output") is False
        and prereg.get("schema") == "nav3r-objectnav-v187-state-synced-confirmatory66-preregistration/v1"
        and prereg.get("created_before_objectnav_outcomes") is True
        and prereg.get("conditions") == ["baseline", "correct"]
        and prereg.get("selection_internal_sha256") == selection.get("selection_sha256")
    ):
        raise RuntimeError("v187 selection or preregistration drifted")
    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    baseline = index_rows(read_rows(args.root / "baseline"), expected, "baseline")
    correct = index_rows(read_rows(args.root / "correct"), expected, "correct")
    baseline_summary = summary(baseline)
    correct_summary = summary(correct)
    delta = {name: correct_summary[name] - baseline_summary[name] for name in METRICS}
    pairs = [
        {
            "identity_sha256": identity,
            "scene_id": baseline[identity]["scene_id"],
            "object_category": baseline[identity]["object_category"],
            "baseline": {name: float(baseline[identity][name]) for name in METRICS},
            "correct": {name: float(correct[identity][name]) for name in METRICS},
        }
        for identity in sorted(expected)
    ]
    schedule = audit_state_synced_schedule(correct)
    small_gain = bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )
    checks = {
        "paired_66_complete": len(baseline) == EXPECTED and len(correct) == EXPECTED,
        "identity_fresh_selection_contract": selection.get("total_excluded_identity_count") == 334,
        "balanced_eleven_per_category": set(selection.get("category_counts", {}).values()) == {11},
        "navigation_translation_map_commit_acceptance_at_least_090": schedule["navigation_translation_map_commit_acceptance_rate"] >= 0.90,
        "state_advance_and_translation_commit_exercised": schedule["state_advance_attempts"] > 0 and schedule["translation_commit_requests"] > 0,
        "request_response_exact": schedule["request_mismatch"] == 0,
        "translation_rule_exact": schedule["invalid_translation"] == 0,
        "state_advance_contract_exact": schedule["state_contract_failure"] == 0,
        "scheduler_target_independent_and_views_retained": schedule["target_dependency"] == 0,
        "same_state_zero_exact": schedule["same_state_zero_total"] > 0 and schedule["same_state_zero_total"] == schedule["same_state_zero_exact"],
        "decision_logits_exact": schedule["decision_total"] > 0 and schedule["decision_total"] == schedule["decision_exact"],
        "point_branch_accepted": schedule["point_accepted"] > 0,
        "correct_above_baseline_small_gain_025": small_gain,
    }
    output = {
        "schema": "nav3r-objectnav-v187-state-synced-confirmatory66-analysis/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "episode_count_per_condition": EXPECTED,
        "scene_count": selection["unique_scene_count"],
        "video_count": EXPECTED * 2,
        "freshness_scope": selection["freshness_scope"],
        "summaries": {"baseline": baseline_summary, "correct": correct_summary},
        "correct_minus_baseline": delta,
        "scene_cluster_bootstrap_ci95_benefit": {
            name: scene_bootstrap(pairs, name, seed=2026082308 + offset)
            for offset, name in enumerate(METRICS)
        },
        "zplusm_and_causal_audit": schedule,
        "pairs": pairs,
        "coordinate_control_status": "deferred_until_positive_main_effect_per_preregistration",
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output["status"] != "passed":
        raise RuntimeError(f"v187 confirmatory66 failed: {checks}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
