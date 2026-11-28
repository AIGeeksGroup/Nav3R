#!/usr/bin/env python3
"""Analyze the conditionally preregistered v187 PTv3-pre coordinate control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

from analyze_objectnav_v185_scheduler_dev24 import METRICS, index_rows, read_rows, summary
from analyze_objectnav_v187_state_synced_confirmatory66 import (
    audit_state_synced_schedule,
    scene_bootstrap,
)


EXPECTED = 66


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    main_analysis = json.loads((args.main_root / "analysis.json").read_text(encoding="utf-8"))
    if not (
        selection.get("schema") == "nav3r-hm3d-objectnav-selection/v187-identity-fresh66"
        and selection.get("episode_count") == EXPECTED
        and prereg.get("schema") == "nav3r-objectnav-v187-state-synced-coordinate66-preregistration/v1"
        and prereg.get("created_before_main_effect_results_were_inspected") is True
        and prereg.get("launch_condition") == "v187_main_effect_analysis_status_passed"
        and prereg.get("selection_internal_sha256") == selection.get("selection_sha256")
        and main_analysis.get("schema") == "nav3r-objectnav-v187-state-synced-confirmatory66-analysis/v1"
        and main_analysis.get("status") == "passed"
    ):
        raise RuntimeError("v187 coordinate control trigger or protocol drifted")
    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    correct = index_rows(read_rows(args.main_root / "correct"), expected, "correct")
    coordinate = index_rows(read_rows(args.control_root / "coordinate"), expected, "coordinate")
    correct_summary = summary(correct)
    coordinate_summary = summary(coordinate)
    delta = {name: correct_summary[name] - coordinate_summary[name] for name in METRICS}
    pairs = [
        {
            "identity_sha256": identity,
            "scene_id": correct[identity]["scene_id"],
            "object_category": correct[identity]["object_category"],
            "coordinate": {name: float(coordinate[identity][name]) for name in METRICS},
            "baseline": {name: float(coordinate[identity][name]) for name in METRICS},
            "correct": {name: float(correct[identity][name]) for name in METRICS},
        }
        for identity in sorted(expected)
    ]
    control_total = control_strong = decision_total = decision_exact = 0
    coordinate_changed: list[float] = []
    grid_changed: list[float] = []
    for row in coordinate.values():
        if row.get("candidate_local_control_mode") != "pre_ptv3_axis_scramble":
            raise RuntimeError("v187 coordinate record control mode drifted")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            control = details.get("pre_ptv3_coordinate_control") or {}
            strong = bool(
                control.get("schema") == "nav3r-pre-ptv3-coordinate-control/v156"
                and control.get("mode") == "pre_ptv3_axis_scramble"
                and control.get("input_feature_tensor_exact") is True
                and control.get("batch_tensor_exact") is True
                and control.get("ptv3_reencoded_after_intervention") is True
                and control.get("goal_coordinates_used") is False
                and control.get("navigation_outcomes_used") is False
                and float(control.get("coordinate_changed_fraction", 0.0)) >= 0.99
                and float(control.get("grid_coordinate_changed_fraction", 0.0)) >= 0.99
            )
            control_total += 1
            control_strong += int(strong)
            coordinate_changed.append(float(control.get("coordinate_changed_fraction", 0.0)))
            grid_changed.append(float(control.get("grid_coordinate_changed_fraction", 0.0)))
            safety = details.get("v183_active_class_safe_audit") or {}
            decision_total += 1
            decision_exact += int(safety.get("decision_logits_exact_frozen_baseline") is True)
    schedule = audit_state_synced_schedule(coordinate)
    small_gain = bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )
    checks = {
        "paired_66_complete": len(correct) == EXPECTED and len(coordinate) == EXPECTED,
        "main_effect_trigger_passed": main_analysis.get("status") == "passed",
        "coordinate_intervention_strong_every_decision": control_total > 0 and control_total == control_strong,
        "navigation_translation_map_commit_acceptance_at_least_090": schedule["navigation_translation_map_commit_acceptance_rate"] >= 0.90,
        "state_advance_contract_exact": schedule["state_contract_failure"] == 0,
        "scheduler_target_independent": schedule["target_dependency"] == 0,
        "decision_logits_exact": decision_total > 0 and decision_total == decision_exact,
        "correct_above_coordinate_small_gain_025": small_gain,
    }
    output = {
        "schema": "nav3r-objectnav-v187-state-synced-coordinate66-analysis/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "episode_count_per_condition": EXPECTED,
        "summaries": {"correct": correct_summary, "coordinate": coordinate_summary},
        "correct_minus_coordinate": delta,
        "scene_cluster_bootstrap_ci95_benefit": {
            name: scene_bootstrap(pairs, name, seed=2026082318 + offset)
            for offset, name in enumerate(METRICS)
        },
        "coordinate_control_audit": {
            "decision_count": control_total,
            "strong_count": control_strong,
            "coordinate_changed_fraction_min": min(coordinate_changed),
            "coordinate_changed_fraction_mean": mean(coordinate_changed),
            "grid_coordinate_changed_fraction_min": min(grid_changed),
        },
        "zplusm_and_scheduler_audit": schedule,
        "pairs": pairs,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if output["status"] != "passed":
        raise RuntimeError(f"v187 coordinate66 failed: {checks}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
