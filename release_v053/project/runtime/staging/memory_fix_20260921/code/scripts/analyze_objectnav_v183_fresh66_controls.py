#!/usr/bin/env python3
"""Analyze v183 PTv3-before-coordinate and PTv3-zero online controls."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from analyze_objectnav_v183_fresh66 import (
    METRICS,
    first_sequence_difference,
    metric_value,
    primitive_action_sequence,
    records_under,
    scene_bootstrap,
    summarize,
)


EXPECTED = 66


def index_rows(rows: list[dict[str, Any]], selected: set[str], label: str) -> dict[str, dict[str, Any]]:
    if any(row.get("status") != "complete" for row in rows):
        raise RuntimeError(f"{label}: incomplete episode")
    indexed = {str(row["identity_sha256"]): row for row in rows}
    if len(indexed) != EXPECTED or set(indexed) != selected:
        raise RuntimeError(f"{label}: identity selection drift")
    for row in rows:
        video = Path(row["video"])
        if not video.is_file() or video.stat().st_size <= 1000:
            raise RuntimeError(f"{label}: missing/truncated video {video}")
    return indexed


def v183_decision_contract(decision: dict[str, Any]) -> dict[str, Any]:
    details = decision.get("details") or {}
    audit = details.get("v183_active_class_safe_audit") or {}
    if not (
        audit.get("schema") == "nav3r-v183-active-class-safe-early-fusion/v1"
        and audit.get("decision_logits_exact_frozen_baseline") is True
        and audit.get("goal_coordinates_used") is False
        and audit.get("teacher_labels_used") is False
        and audit.get("navigation_outcomes_used") is False
    ):
        raise RuntimeError("v183 control decision contract failed")
    return details


def positive_small_gain(delta: dict[str, float]) -> bool:
    return bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )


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
    if not (
        selection.get("schema")
        == "nav3r-hm3d-objectnav-selection/v183-identity-fresh66"
        and selection.get("selection_sha256")
        == "b6d0521aeb21a3d88b8750c5d2e0a08437f4497862613d58797752515a8a6ac0"
    ):
        raise RuntimeError("v183 control selection drifted")
    if not (
        prereg.get("schema")
        == "nav3r-objectnav-v183-identity-fresh66-controls-preregistration/v1"
        and prereg.get("created_before_control_outcomes") is True
        and prereg.get("conditions") == ["pre_ptv3_axis_scramble", "ptv3_backbone_zero"]
        and prereg.get("selection_internal_sha256")
        == selection["selection_sha256"]
    ):
        raise RuntimeError("v183 controls preregistration drifted")
    selected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    rows = {
        "baseline": records_under(args.main_root / "baseline", EXPECTED),
        "correct": records_under(args.main_root / "correct", EXPECTED),
        "coordinate": records_under(args.control_root / "coordinate", EXPECTED),
        "ptv3_zero": records_under(args.control_root / "ptv3_zero", EXPECTED),
    }
    indexed = {
        label: index_rows(arm, selected, label) for label, arm in rows.items()
    }

    coordinate_decisions = 0
    coordinate_changed_fraction: list[float] = []
    grid_changed_fraction: list[float] = []
    coordinate_ptv3_reencoded = 0
    ptv3_zero_decisions = 0
    ptv3_zero_ground_exact = 0
    ptv3_zero_decision_exact = 0
    for row in rows["coordinate"]:
        if row.get("candidate_local_control_mode") != "pre_ptv3_axis_scramble":
            raise RuntimeError("coordinate arm mode drifted")
        for decision in row.get("decision_trace") or []:
            details = v183_decision_contract(decision)
            audit = details.get("pre_ptv3_coordinate_control") or {}
            if not (
                audit.get("schema") == "nav3r-pre-ptv3-coordinate-control/v156"
                and audit.get("mode") == "pre_ptv3_axis_scramble"
                and audit.get("input_feature_tensor_exact") is True
                and audit.get("batch_tensor_exact") is True
                and audit.get("ptv3_reencoded_after_intervention") is True
                and audit.get("goal_coordinates_used") is False
                and audit.get("navigation_outcomes_used") is False
            ):
                raise RuntimeError("coordinate arm did not perform the PTv3-before intervention")
            changed = float(audit["coordinate_changed_fraction"])
            grid_changed = float(audit["grid_coordinate_changed_fraction"])
            if changed < 0.99 or grid_changed < 0.99:
                raise RuntimeError("coordinate intervention was not sufficiently strong")
            coordinate_changed_fraction.append(changed)
            grid_changed_fraction.append(grid_changed)
            coordinate_ptv3_reencoded += 1
            coordinate_decisions += 1
    for row in rows["ptv3_zero"]:
        if row.get("candidate_local_control_mode") != "ptv3_backbone_zero":
            raise RuntimeError("PTv3-zero arm mode drifted")
        for decision in row.get("decision_trace") or []:
            details = v183_decision_contract(decision)
            ground_exact = float(details.get("nav3r_ground_max_abs_delta", -1.0)) == 0.0
            decision_exact = float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
            ptv3_zero_ground_exact += int(ground_exact)
            ptv3_zero_decision_exact += int(decision_exact)
            ptv3_zero_decisions += 1
    if coordinate_decisions < 1 or coordinate_ptv3_reencoded != coordinate_decisions:
        raise RuntimeError("coordinate control was not exercised")
    if not (
        ptv3_zero_decisions > 0
        and ptv3_zero_ground_exact == ptv3_zero_decisions
        and ptv3_zero_decision_exact == ptv3_zero_decisions
    ):
        raise RuntimeError("PTv3-zero logits did not return exactly to baseline")

    ptv3_zero_exact_actions = 0
    ptv3_zero_exact_metrics = 0
    coordinate_action_divergences = 0
    pairs: list[dict[str, Any]] = []
    for identity in sorted(selected):
        baseline = indexed["baseline"][identity]
        correct = indexed["correct"][identity]
        coordinate = indexed["coordinate"][identity]
        zero = indexed["ptv3_zero"][identity]
        baseline_actions = primitive_action_sequence(baseline)
        ptv3_zero_exact_actions += int(
            first_sequence_difference(baseline_actions, primitive_action_sequence(zero))
            is None
        )
        coordinate_action_divergences += int(
            first_sequence_difference(
                primitive_action_sequence(correct), primitive_action_sequence(coordinate)
            )
            is not None
        )
        metric_exact = all(
            metric_value(baseline, name) == metric_value(zero, name)
            for name in METRICS
        )
        ptv3_zero_exact_metrics += int(metric_exact)
        pairs.append(
            {
                "identity_sha256": identity,
                "scene_id": baseline["scene_id"],
                "episode_id": baseline["episode_id"],
                "object_category": baseline["object_category"],
                "correct": {name: metric_value(correct, name) for name in METRICS},
                "baseline": {
                    name: metric_value(coordinate, name) for name in METRICS
                },
                "coordinate": {name: metric_value(coordinate, name) for name in METRICS},
            }
        )
    if ptv3_zero_exact_actions != EXPECTED or ptv3_zero_exact_metrics != EXPECTED:
        raise RuntimeError("PTv3-zero online trajectory/metrics are not exact baseline")

    summaries = {label: summarize(arm) for label, arm in rows.items()}
    correct_minus_coordinate = {
        name: summaries["correct"][name] - summaries["coordinate"][name]
        for name in METRICS
    }
    paired = {
        name: scene_bootstrap(pairs, name, larger_is_better)
        for name, larger_is_better in METRICS.items()
    }
    output = {
        "schema": "nav3r-objectnav-v183-identity-fresh66-controls-analysis/v1",
        "status": "passed",
        "episode_count_per_condition": EXPECTED,
        "scene_count": 14,
        "total_video_count_across_main_and_controls": 264,
        "summaries": summaries,
        "correct_minus_coordinate": correct_minus_coordinate,
        "correct_vs_coordinate_scene_cluster_bootstrap_report_only": paired,
        "coordinate_control_audit": {
            "decision_count": coordinate_decisions,
            "coordinate_changed_fraction_min": min(coordinate_changed_fraction),
            "coordinate_changed_fraction_mean": mean(coordinate_changed_fraction),
            "grid_coordinate_changed_fraction_min": min(grid_changed_fraction),
            "input_features_exact_and_ptv3_reencoded_every_decision": True,
            "correct_coordinate_action_trajectory_divergence_count": coordinate_action_divergences,
        },
        "ptv3_zero_audit": {
            "decision_count": ptv3_zero_decisions,
            "ground_and_decision_logits_exact_baseline_every_decision": True,
            "primitive_action_trajectory_exact_baseline_count": ptv3_zero_exact_actions,
            "metric_vector_exact_baseline_count": ptv3_zero_exact_metrics,
        },
        "causal_small_gain_gate": {
            "definition": (
                "correct minus coordinate has positive SR@0.25 or SPL@0.25, "
                "or jointly positive SoftSPL and lower final DTG; CI report-only; "
                "PTv3-zero must be exact baseline"
            ),
            "passed": positive_small_gain(correct_minus_coordinate),
            "bootstrap_ci_is_reported_not_a_hard_gate": True,
        },
        "pairs": pairs,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
