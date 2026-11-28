#!/usr/bin/env python3
"""Audit whether the large paired v187 ObjectNav effect is internally credible."""

from __future__ import annotations

import argparse
from collections import defaultdict
from itertools import zip_longest
import json
from pathlib import Path
from statistics import mean, median
from typing import Any


METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)

EXACT_FIELDS = (
    "identity_sha256",
    "scene_id",
    "episode_id",
    "episode_index",
    "object_category",
    "initial_dtg_m",
    "initial_scan_steps",
    "initial_scan_turn_degrees",
    "initial_scan_full_rotation_degrees",
    "initial_scan_consumes_step_budget",
    "initial_scan_uses_goal_category",
    "initial_scan_uses_goal_coordinates",
    "maximum_episode_steps",
    "maximum_waypoint_actions",
    "navigation_step_budget",
    "move_forward_step_m",
    "navigation_turn_degrees",
    "minimum_forward_displacement_m",
    "sensor_resolution",
    "depth_sensor_resolution",
    "sensor_hfov_degrees",
    "depth_range_m",
    "mtu3d_stage1_checkpoint_sha256",
    "mtu3d_stage2_checkpoint_sha256",
    "mtu3d_stage2_coordinate_frame",
    "shared_task_adapter_checkpoint_sha256",
    "low_level_controller",
    "low_level_follower_input",
    "high_level_waypoint_source",
    "oracle_shortest_path_controller_used",
    "low_level_controller_is_oracle_navmesh_executor",
    "official_goal_coordinates_passed_to_policy",
    "official_goal_coordinates_passed_to_low_level_controller",
    "evaluation_uses_all_official_goal_viewpoints",
    "success_010m_requires_stop",
    "success_025m_requires_stop",
    "success_010m_source",
    "success_025m_source",
)


def read_rows(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row["identity_sha256"])
            if identity in rows:
                raise RuntimeError(f"duplicate identity {identity} under {root}")
            rows[identity] = row
    return rows


def first_divergence(left: list[str], right: list[str]) -> int | None:
    for index, (a, b) in enumerate(zip_longest(left, right, fillvalue="<END>")):
        if a != b:
            return index
    return None


def grouped_effect(
    pairs: list[dict[str, Any]], key: str, metric: str
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        groups[str(pair[key])].append(pair)
    result: dict[str, dict[str, float | int]] = {}
    for name, rows in sorted(groups.items()):
        deltas = [
            float(row["correct"][metric]) - float(row["baseline"][metric])
            for row in rows
        ]
        result[name] = {
            "episode_count": len(rows),
            "correct_minus_baseline": mean(deltas),
            "rescue": sum(value > 0 for value in deltas),
            "harm": sum(value < 0 for value in deltas),
            "tie": sum(value == 0 for value in deltas),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    if not (
        selection.get("schema") == "nav3r-hm3d-objectnav-selection/v187-identity-fresh66"
        and selection.get("navigation_metrics_read_or_used") is False
        and analysis.get("schema") == "nav3r-objectnav-v187-state-synced-confirmatory66-analysis/v1"
        and analysis.get("status") == "passed"
    ):
        raise RuntimeError("v187 selection or completed analysis contract drifted")
    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    baseline = read_rows(args.root / "baseline")
    correct = read_rows(args.root / "correct")
    if set(baseline) != expected or set(correct) != expected:
        raise RuntimeError("baseline/correct identities do not match the fixed selection")

    field_mismatches: dict[str, list[str]] = defaultdict(list)
    per_pair: list[dict[str, Any]] = []
    success_contract_failures: list[dict[str, Any]] = []
    policy_goal_leakage: list[str] = []
    for identity in sorted(expected):
        left, right = baseline[identity], correct[identity]
        for field in EXACT_FIELDS:
            if left.get(field) != right.get(field):
                field_mismatches[field].append(identity)
        for condition, row in (("baseline", left), ("correct", right)):
            if row.get("official_goal_coordinates_passed_to_policy") is not False:
                policy_goal_leakage.append(f"{condition}:{identity}:policy_goal_coordinates")
            if row.get("official_goal_coordinates_passed_to_low_level_controller") is not False:
                policy_goal_leakage.append(f"{condition}:{identity}:low_level_goal_coordinates")
            if row.get("high_level_waypoint_source") != "frozen_mtu3d_model_output_only":
                policy_goal_leakage.append(f"{condition}:{identity}:high_level_waypoint_source")
            if row.get("low_level_follower_input") != "model waypoint snapped to current agent navmesh island":
                policy_goal_leakage.append(f"{condition}:{identity}:low_level_follower_input")
            if int(row["success_010m"]) and not (
                float(row["final_dtg_m"]) <= 0.10 + 1e-6 and bool(row["stop_called"])
            ):
                success_contract_failures.append(
                    {"condition": condition, "identity_sha256": identity, "metric": "success_010m"}
                )
            if int(row["success_025m"]) and not float(row["final_dtg_m"]) <= 0.25 + 1e-6:
                success_contract_failures.append(
                    {"condition": condition, "identity_sha256": identity, "metric": "success_025m"}
                )
        left_actions = [str(item.get("action")) for item in left.get("action_trace") or []]
        right_actions = [str(item.get("action")) for item in right.get("action_trace") or []]
        divergence = first_divergence(left_actions, right_actions)
        per_pair.append(
            {
                "identity_sha256": identity,
                "scene_id": str(left["scene_id"]),
                "object_category": str(left["object_category"]),
                "initial_dtg_m": float(left["initial_dtg_m"]),
                "baseline": {name: float(left[name]) for name in METRICS},
                "correct": {name: float(right[name]) for name in METRICS},
                "action_trace_exact": divergence is None,
                "first_action_divergence": divergence,
                "baseline_action_count": len(left_actions),
                "correct_action_count": len(right_actions),
                "baseline_decision_count": len(left.get("decision_trace") or []),
                "correct_decision_count": len(right.get("decision_trace") or []),
            }
        )

    rescue_harm: dict[str, dict[str, int]] = {}
    for metric in METRICS:
        values = [
            float(pair["correct"][metric]) - float(pair["baseline"][metric])
            for pair in per_pair
        ]
        if metric in {"final_dtg_m", "collision_per_action_rate"}:
            values = [-value for value in values]
        rescue_harm[metric] = {
            "benefit": sum(value > 1e-12 for value in values),
            "harm": sum(value < -1e-12 for value in values),
            "tie": sum(abs(value) <= 1e-12 for value in values),
        }

    sr25_rescues = [
        pair
        for pair in per_pair
        if float(pair["baseline"]["success_025m"]) == 0.0
        and float(pair["correct"]["success_025m"]) == 1.0
    ]
    rescue_baseline_dtg = [
        float(pair["baseline"]["final_dtg_m"]) for pair in sr25_rescues
    ]
    rescue_correct_dtg = [
        float(pair["correct"]["final_dtg_m"]) for pair in sr25_rescues
    ]

    divergences = [
        int(pair["first_action_divergence"])
        for pair in per_pair
        if pair["first_action_divergence"] is not None
    ]
    initial_dtg = [float(pair["initial_dtg_m"]) for pair in per_pair]
    scene_sr25 = grouped_effect(per_pair, "scene_id", "success_025m")
    category_sr25 = grouped_effect(per_pair, "object_category", "success_025m")
    positive_scenes = sum(float(row["correct_minus_baseline"]) > 0 for row in scene_sr25.values())
    negative_scenes = sum(float(row["correct_minus_baseline"]) < 0 for row in scene_sr25.values())

    schedule = analysis["zplusm_and_causal_audit"]
    checks = {
        "fixed_selection_exact": set(baseline) == expected and set(correct) == expected,
        "all_paired_protocol_fields_exact": not field_mismatches,
        "initial_dtg_exact_by_identity": "initial_dtg_m" not in field_mismatches,
        "success_metric_contract_exact": not success_contract_failures,
        "no_official_goal_coordinate_or_high_level_oracle_leakage": not policy_goal_leakage,
        "sr25_has_more_rescues_than_harms": rescue_harm["success_025m"]["benefit"] > rescue_harm["success_025m"]["harm"],
        "sr25_not_single_scene_only": positive_scenes >= 2,
        "navigation_translation_acceptance_at_least_090": float(schedule["navigation_translation_map_commit_acceptance_rate"]) >= 0.90,
        "same_state_zero_exact": int(schedule["same_state_zero_total"]) == int(schedule["same_state_zero_exact"]),
        "decision_logits_exact": int(schedule["decision_total"]) == int(schedule["decision_exact"]),
        "scheduler_target_independent": int(schedule["target_dependency"]) == 0,
    }
    output = {
        "schema": "nav3r-objectnav-v187-large-effect-reliability-audit/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "episode_count": len(per_pair),
        "scene_count": len(scene_sr25),
        "category_count": len(category_sr25),
        "selection_was_fixed_without_navigation_metrics": selection.get("navigation_metrics_read_or_used") is False,
        "paired_exact_field_mismatches": dict(field_mismatches),
        "success_contract_failures": success_contract_failures,
        "policy_goal_leakage": policy_goal_leakage,
        "low_level_execution_scope": {
            "greedy_geodesic_follower_used": all(
                bool(row.get("oracle_shortest_path_controller_used"))
                and bool(row.get("low_level_controller_is_oracle_navmesh_executor"))
                for row in list(baseline.values()) + list(correct.values())
            ),
            "follower_input": "model waypoint snapped to current agent navmesh island",
            "official_goal_coordinates_passed_to_policy": False,
            "official_goal_coordinates_passed_to_low_level_controller": False,
            "interpretation": (
                "Habitat GreedyGeodesicFollower is an ideal navmesh low-level executor, "
                "but its target is the frozen MTU3D-selected waypoint rather than the "
                "official ObjectNav goal coordinates or an oracle goal shortest path."
            ),
        },
        "initial_dtg_distribution_m": {
            "minimum": min(initial_dtg),
            "median": median(initial_dtg),
            "mean": mean(initial_dtg),
            "maximum": max(initial_dtg),
        },
        "rescue_harm": rescue_harm,
        "sr25_rescue_threshold_margin": {
            "rescue_count": len(sr25_rescues),
            "baseline_final_dtg_m": {
                "minimum": min(rescue_baseline_dtg),
                "median": median(rescue_baseline_dtg),
                "mean": mean(rescue_baseline_dtg),
                "maximum": max(rescue_baseline_dtg),
            },
            "correct_final_dtg_m": {
                "minimum": min(rescue_correct_dtg),
                "median": median(rescue_correct_dtg),
                "mean": mean(rescue_correct_dtg),
                "maximum": max(rescue_correct_dtg),
            },
            "correct_at_or_below_010m": sum(value <= 0.10 for value in rescue_correct_dtg),
            "correct_between_010m_and_020m": sum(
                0.10 < value <= 0.20 for value in rescue_correct_dtg
            ),
            "correct_between_020m_and_025m": sum(
                0.20 < value <= 0.25 for value in rescue_correct_dtg
            ),
            "interpretation": (
                "Checks whether the large SR@0.25 gain is dominated by tiny "
                "threshold-edge crossings."
            ),
        },
        "trajectory_divergence": {
            "exact_episode_count": sum(pair["action_trace_exact"] for pair in per_pair),
            "divergent_episode_count": len(divergences),
            "first_divergence_min": min(divergences) if divergences else None,
            "first_divergence_median": median(divergences) if divergences else None,
            "first_divergence_max": max(divergences) if divergences else None,
        },
        "sr25_by_scene": scene_sr25,
        "sr25_by_category": category_sr25,
        "state_sync_and_causal_audit": schedule,
        "per_pair": per_pair,
        "interpretation": (
            "This audit tests internal consistency, pairing, leakage, concentration, and metric contracts. "
            "It does not by itself prove causal dependence on correct geometry; the preregistered "
            "PTv3-pre coordinate intervention remains the stronger causal test."
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
