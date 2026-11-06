#!/usr/bin/env python3
"""Analyze the preregistered v184 fresh ObjectNav confirmation panel."""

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
COUNTERFACTUAL_SCHEMA = "nav3r-objectnav-shared-candidate-counterfactual-audit/v152"


def index_rows(
    rows: list[dict[str, Any]], selected: set[str], label: str
) -> dict[str, dict[str, Any]]:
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


def positive_small_gain(delta: dict[str, float]) -> bool:
    return bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )


def zplusm_acceptance(rows: list[dict[str, Any]]) -> dict[str, Any]:
    accepted = 0
    valid = 0
    episode_rates: list[float] = []
    for row in rows:
        row_accepted = 0
        row_valid = 0
        for action in row.get("action_trace") or []:
            response = (
                action.get("scan_update")
                if action.get("phase") == "initial_scan"
                else action.get("navigation_point_update")
            ) or {}
            runtime = response.get("zplusm_runtime") or {}
            flag = runtime.get("zplusm_update_accepted")
            if flag is None:
                continue
            row_valid += 1
            row_accepted += int(bool(flag))
        valid += row_valid
        accepted += row_accepted
        episode_rates.append(row_accepted / max(1, row_valid))
    return {
        "accepted": accepted,
        "valid_attempts": valid,
        "combined_rate": accepted / max(1, valid),
        "minimum_episode_rate": min(episode_rates),
        "mean_episode_rate": mean(episode_rates),
        "episodes_at_least_090": sum(value >= 0.90 for value in episode_rates),
    }


def benefit_pairs(
    reference: dict[str, dict[str, Any]],
    correct: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    return [
        {
            "identity_sha256": identity,
            "scene_id": reference[identity]["scene_id"],
            "episode_id": reference[identity]["episode_id"],
            "object_category": reference[identity]["object_category"],
            "baseline": {
                name: metric_value(reference[identity], name) for name in METRICS
            },
            "correct": {
                name: metric_value(correct[identity], name) for name in METRICS
            },
        }
        for identity in sorted(reference)
    ]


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
        selection.get("schema")
        == "nav3r-hm3d-objectnav-selection/v184-confirmatory66"
        and selection.get("split") == "val"
        and int(selection.get("episode_count", -1)) == EXPECTED
        and int(selection.get("unique_scene_count", -1)) == 14
        and selection.get("navigation_metrics_read_or_used") is False
        and selection.get("navigation_metric_fields_copied_to_output") is False
    ):
        raise RuntimeError("v184 selection drifted")
    if not (
        prereg.get("schema")
        == "nav3r-objectnav-v184-confirmatory66-preregistration/v1"
        and prereg.get("created_before_objectnav_outcomes") is True
        and prereg.get("conditions")
        == ["baseline", "correct", "pre_ptv3_axis_scramble"]
        and prereg.get("selection_internal_sha256")
        == selection.get("selection_sha256")
        and prereg.get("zero_control_scope")
        == "same_process_same_candidate_snapshot_every_point_decision"
    ):
        raise RuntimeError("v184 preregistration drifted")

    selected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    rows = {
        "baseline": records_under(args.root / "baseline", EXPECTED),
        "correct": records_under(args.root / "correct", EXPECTED),
        "coordinate": records_under(args.root / "coordinate", EXPECTED),
    }
    indexed = {
        label: index_rows(arm, selected, label) for label, arm in rows.items()
    }

    counterfactual_decisions = 0
    strict_zero_decisions = 0
    correct_signal_decisions = 0
    final_decision_exact = 0
    v183_decisions = 0
    v183_point_accepted = 0
    coordinate_decisions = 0
    coordinate_changed: list[float] = []
    coordinate_grid_changed: list[float] = []
    coordinate_reencoded = 0
    for label in ("correct", "coordinate"):
        expected_mode = "none" if label == "correct" else "pre_ptv3_axis_scramble"
        for row in rows[label]:
            if row.get("candidate_local_control_mode") != expected_mode:
                raise RuntimeError(f"{label}: candidate-local control mode drifted")
            for decision in row.get("decision_trace") or []:
                details = decision.get("details") or {}
                if label == "correct":
                    shared = details.get("shared_counterfactual_audit_v152") or {}
                    if not (
                        shared.get("schema") == COUNTERFACTUAL_SCHEMA
                        and shared.get("same_process") is True
                        and shared.get("same_stage2_batch_object") is True
                        and shared.get("same_candidate_snapshot") is True
                        and shared.get("tolerance_used") is False
                    ):
                        raise RuntimeError(
                            "correct: shared counterfactual audit missing"
                        )
                    counterfactual_decisions += 1
                    strict_zero = bool(shared.get("strict_zero_identity_passed"))
                    for control in (
                        "zero_point_evidence_minus_baseline",
                        "ptv3_backbone_zero_minus_baseline",
                    ):
                        comparison = shared.get(control) or {}
                        strict_zero &= bool(comparison.get("all_task_logits_exact"))
                        for head in ("ground_logits", "decision_logits"):
                            strict_zero &= bool(
                                (comparison.get(head) or {}).get("exact")
                            )
                            strict_zero &= float(
                                (comparison.get(head) or {}).get(
                                    "max_abs_delta", -1.0
                                )
                            ) == 0.0
                    strict_zero_decisions += int(strict_zero)
                    correct_signal_decisions += int(
                        not bool(
                            (shared.get("correct_minus_baseline") or {}).get(
                                "all_task_logits_exact", True
                            )
                        )
                    )
                v183 = details.get("v183_active_class_safe_audit") or {}
                if not (
                    v183.get("schema") == "nav3r-v183-active-class-safe-early-fusion/v1"
                    and v183.get("goal_coordinates_used") is False
                    and v183.get("teacher_labels_used") is False
                    and v183.get("navigation_outcomes_used") is False
                ):
                    raise RuntimeError(f"{label}: v183 safety audit missing")
                v183_decisions += 1
                v183_point_accepted += int(v183.get("accept_point_branch") is True)
                final_decision_exact += int(
                    v183.get("decision_logits_exact_frozen_baseline") is True
                )
                if label == "coordinate":
                    control = details.get("pre_ptv3_coordinate_control") or {}
                    if not (
                        control.get("schema")
                        == "nav3r-pre-ptv3-coordinate-control/v156"
                        and control.get("mode") == "pre_ptv3_axis_scramble"
                        and control.get("input_feature_tensor_exact") is True
                        and control.get("batch_tensor_exact") is True
                        and control.get("ptv3_reencoded_after_intervention") is True
                        and control.get("goal_coordinates_used") is False
                        and control.get("navigation_outcomes_used") is False
                    ):
                        raise RuntimeError("coordinate intervention contract failed")
                    coordinate_decisions += 1
                    coordinate_changed.append(
                        float(control["coordinate_changed_fraction"])
                    )
                    coordinate_grid_changed.append(
                        float(control["grid_coordinate_changed_fraction"])
                    )
                    coordinate_reencoded += 1

    summaries = {label: summarize(arm) for label, arm in rows.items()}
    main_delta = {
        name: summaries["correct"][name] - summaries["baseline"][name]
        for name in METRICS
    }
    coordinate_delta = {
        name: summaries["correct"][name] - summaries["coordinate"][name]
        for name in METRICS
    }
    main_pairs = benefit_pairs(indexed["baseline"], indexed["correct"])
    coordinate_pairs = benefit_pairs(indexed["coordinate"], indexed["correct"])
    main_bootstrap = {
        name: scene_bootstrap(main_pairs, name, larger_is_better)
        for name, larger_is_better in METRICS.items()
    }
    coordinate_bootstrap = {
        name: scene_bootstrap(coordinate_pairs, name, larger_is_better)
        for name, larger_is_better in METRICS.items()
    }
    main_action_divergence = sum(
        first_sequence_difference(
            primitive_action_sequence(indexed["baseline"][identity]),
            primitive_action_sequence(indexed["correct"][identity]),
        )
        is not None
        for identity in selected
    )
    coordinate_action_divergence = sum(
        first_sequence_difference(
            primitive_action_sequence(indexed["correct"][identity]),
            primitive_action_sequence(indexed["coordinate"][identity]),
        )
        is not None
        for identity in selected
    )
    reconstruction = {
        label: zplusm_acceptance(rows[label]) for label in ("correct", "coordinate")
    }
    reconstruction_target = all(
        result["combined_rate"] >= 0.90 for result in reconstruction.values()
    )
    gates = {
        "same_state_zero_exact_every_point_decision": (
            counterfactual_decisions > 0
            and strict_zero_decisions == counterfactual_decisions
        ),
        "correct_point_signal_exercised": correct_signal_decisions > 0,
        "v183_point_branch_accepted": v183_point_accepted > 0,
        "final_decision_logits_exact_baseline_every_decision": (
            final_decision_exact == v183_decisions
        ),
        "coordinate_intervention_strong_every_decision": (
            coordinate_decisions > 0
            and coordinate_reencoded == coordinate_decisions
            and min(coordinate_changed) >= 0.99
            and min(coordinate_grid_changed) >= 0.99
        ),
        "correct_above_baseline_small_gain": positive_small_gain(main_delta),
        "correct_above_coordinate_small_gain": positive_small_gain(coordinate_delta),
        "correct_not_more_success_harm_than_rescue_vs_baseline_025": (
            main_bootstrap["success_025m"]["episode_direction"]["positive"]
            >= main_bootstrap["success_025m"]["episode_direction"]["negative"]
        ),
        "correct_not_more_success_harm_than_rescue_vs_coordinate_025": (
            coordinate_bootstrap["success_025m"]["episode_direction"]["positive"]
            >= coordinate_bootstrap["success_025m"]["episode_direction"]["negative"]
        ),
        "zplusm_action_update_acceptance_at_least_090": reconstruction_target,
    }
    output = {
        "schema": "nav3r-objectnav-v184-confirmatory66-analysis/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "episode_count_per_condition": EXPECTED,
        "scene_count": 14,
        "video_count": EXPECTED * 3,
        "freshness_scope": "episode_identity_only_not_scene_pristine",
        "summaries": summaries,
        "correct_minus_baseline": main_delta,
        "correct_minus_coordinate": coordinate_delta,
        "correct_vs_baseline_scene_cluster_bootstrap": main_bootstrap,
        "correct_vs_coordinate_scene_cluster_bootstrap": coordinate_bootstrap,
        "action_trajectory_divergence": {
            "baseline_vs_correct": main_action_divergence,
            "correct_vs_coordinate": coordinate_action_divergence,
        },
        "same_state_counterfactual_audit": {
            "decision_count": counterfactual_decisions,
            "strict_zero_identity_count": strict_zero_decisions,
            "correct_signal_nonzero_count": correct_signal_decisions,
        },
        "v183_safety_audit": {
            "decision_count": v183_decisions,
            "point_branch_accepted_count": v183_point_accepted,
            "final_decision_logits_exact_count": final_decision_exact,
        },
        "coordinate_control_audit": {
            "decision_count": coordinate_decisions,
            "ptv3_reencoded_count": coordinate_reencoded,
            "coordinate_changed_fraction_min": min(coordinate_changed),
            "coordinate_changed_fraction_mean": mean(coordinate_changed),
            "grid_coordinate_changed_fraction_min": min(coordinate_grid_changed),
        },
        "zplusm_reconstruction": reconstruction,
        "preregistered_gates": gates,
        "failed_gates": [name for name, passed in gates.items() if not passed],
        "pairs": {
            "correct_vs_baseline": main_pairs,
            "correct_vs_coordinate": coordinate_pairs,
        },
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
