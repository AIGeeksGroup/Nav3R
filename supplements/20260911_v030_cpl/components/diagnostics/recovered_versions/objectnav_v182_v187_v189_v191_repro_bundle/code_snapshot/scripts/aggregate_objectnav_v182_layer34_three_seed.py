#!/usr/bin/env python3
"""Aggregate the preregistered v182 Phase-B held-out-train direction gate."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev
from typing import Any


SCHEMA = "nav3r-objectnav-v182-layer34-three-seed-aggregate/v1"
REPORT_SCHEMA = "nav3r-mtu3d-ptv3-layer34-quality-gate-training/v182"
SEEDS = (42, 123, 777)


def _selected_record(report: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    history = report.get("history") or []
    initial = [row for row in history if int(row.get("step", -1)) == 0]
    selected = [
        row for row in history
        if int(row.get("step", -1)) == int(report.get("best_step", -2))
    ]
    if len(initial) != 1 or len(selected) != 1:
        raise ValueError("v182 history lacks a unique step0 or selected checkpoint")
    return initial[0], selected[0]


def aggregate(reports: list[dict[str, Any]]) -> dict[str, Any]:
    if len(reports) != 3 or {int(row["seed"]) for row in reports} != set(SEEDS):
        raise ValueError("v182 aggregation requires exactly seeds 42/123/777")
    task_shas = {
        str(row.get("shared_task_adapter_checkpoint_sha256")) for row in reports
    }
    label_shas = {str(row.get("teacher_label_sha256")) for row in reports}
    source_shas: set[str] = set()
    seed_results: dict[str, Any] = {}
    for report in sorted(reports, key=lambda row: int(row["seed"])):
        if report.get("schema") != REPORT_SCHEMA:
            raise ValueError("v182 report schema drifted")
        if report.get("fusion_mode") != "objectnav_v182_gate":
            raise ValueError("v182 aggregation requires Phase-B quality-gate reports")
        initial, selected = _selected_record(report)
        source_sha = str(report.get("v182_frozen_source_adapter_sha256"))
        source_shas.add(source_sha)
        metrics: dict[str, float] = {}
        for name in ("ground", "joint", "decision", "online_action"):
            key = f"selection_{name}_accuracy"
            metrics[f"baseline_{name}_accuracy"] = float(initial[key])
            metrics[f"correct_{name}_accuracy"] = float(selected[key])
            metrics[f"{name}_gain"] = float(selected[key]) - float(initial[key])
        seed_results[str(int(report["seed"]))] = {
            "status": report.get("status"),
            "adapter_sha256": report.get("adapter_checkpoint_sha256"),
            "source_adapter_sha256": source_sha,
            "best_step": int(report["best_step"]),
            **metrics,
            "online_action_rescue_count": int(
                selected.get("selection_online_action_rescue_count", 0)
            ),
            "online_action_harm_count": int(
                selected.get("selection_online_action_harm_count", 0)
            ),
            "online_action_net_rescue_count": int(
                selected.get("selection_online_action_net_rescue_count", 0)
            ),
            "ptv3_zero_exact_baseline": all(
                (report.get("v182_dynamic_layer34_source_audit") or {}).get(key)
                is True
                for key in (
                    "ptv3_zero_public_query_delta_exact_zero",
                    "ptv3_zero_public_ground_exact_cached_baseline",
                    "ptv3_zero_public_decision_exact_cached_baseline",
                )
            ),
            "frozen_integrity": (
                (report.get("overall_gates") or {}).get("frozen_integrity_passed")
                is True
            ),
            "dynamic_layer34_audit": (
                (report.get("v182_dynamic_layer34_source_audit") or {}).get("passed")
                is True
            ),
            "onpolicy_label_acceptance": (
                (report.get("v182_onpolicy_label_acceptance") or {}).get("passed")
                is True
            ),
            "formal_hm3d_validation_touched": report.get(
                "formal_hm3d_validation_touched"
            ),
            "controls_used_for_training": report.get("controls_used_for_training"),
            "controls_used_for_checkpoint_selection": report.get(
                "controls_used_for_checkpoint_selection"
            ),
        }

    online_gains = [
        seed_results[str(seed)]["online_action_gain"] for seed in SEEDS
    ]
    ground_gains = [seed_results[str(seed)]["ground_gain"] for seed in SEEDS]
    joint_gains = [seed_results[str(seed)]["joint_gain"] for seed in SEEDS]
    checks = {
        "all_phase_b_reports_ready": all(
            row.get("status") == "phase1_ready" for row in reports
        ),
        "mean_online_action_gain_strictly_positive": mean(online_gains) > 0.0,
        "at_least_two_of_three_online_action_gains_positive": sum(
            value > 0.0 for value in online_gains
        ) >= 2,
        "mean_ground_gain_nonnegative": mean(ground_gains) >= 0.0,
        "no_seed_online_action_below_baseline_by_more_than_half_pp": (
            min(online_gains) >= -0.005
        ),
        "aggregate_online_rescue_exceeds_harm": sum(
            seed_results[str(seed)]["online_action_net_rescue_count"]
            for seed in SEEDS
        ) > 0,
        "ptv3_zero_exact_baseline_all_seeds": all(
            row["ptv3_zero_exact_baseline"] for row in seed_results.values()
        ),
        "frozen_integrity_all_seeds": all(
            row["frozen_integrity"] for row in seed_results.values()
        ),
        "dynamic_layer34_audit_all_seeds": all(
            row["dynamic_layer34_audit"] for row in seed_results.values()
        ),
        "onpolicy_labels_all_seeds": all(
            row["onpolicy_label_acceptance"] for row in seed_results.values()
        ),
        "three_fold_specific_sources_present": len(source_shas) == 3
        and not (source_shas & {"None", ""}),
        "same_shared_task_baseline_all_seeds": len(task_shas) == 1
        and not (task_shas & {"None", ""}),
        "same_online_label_file_all_seeds": len(label_shas) == 1
        and not (label_shas & {"None", ""}),
        "formal_hm3d_validation_untouched_all_seeds": all(
            row["formal_hm3d_validation_touched"] is False
            for row in seed_results.values()
        ),
        "controls_unused_for_training_and_selection_all_seeds": all(
            row["controls_used_for_training"] is False
            and row["controls_used_for_checkpoint_selection"] is False
            for row in seed_results.values()
        ),
    }
    selected_seed = min(
        SEEDS,
        key=lambda seed: (
            -seed_results[str(seed)]["online_action_gain"],
            seed_results[str(seed)]["online_action_harm_count"],
            -seed_results[str(seed)]["ground_gain"],
            seed,
        ),
    )
    return {
        "schema": SCHEMA,
        "passed": all(checks.values()),
        "checks": checks,
        "mean_ground_gain": mean(ground_gains),
        "std_ground_gain_population": pstdev(ground_gains),
        "mean_joint_gain": mean(joint_gains),
        "std_joint_gain_population": pstdev(joint_gains),
        "mean_online_action_gain": mean(online_gains),
        "std_online_action_gain_population": pstdev(online_gains),
        "positive_online_action_seed_count": sum(
            value > 0.0 for value in online_gains
        ),
        "aggregate_online_net_rescue_minus_harm": sum(
            seed_results[str(seed)]["online_action_net_rescue_count"]
            for seed in SEEDS
        ),
        "seed_results": seed_results,
        "source_adapter_sha256_by_seed": {
            str(seed): seed_results[str(seed)]["source_adapter_sha256"]
            for seed in SEEDS
        },
        "shared_task_adapter_sha256": next(iter(task_shas)),
        "teacher_label_sha256": next(iter(label_shas)),
        "predeclared_online_seed_selection": {
            "rule": (
                "largest_heldout_train_online_action_gain_then_lower_harm_"
                "then_larger_ground_gain"
            ),
            "formal_hm3d_validation_used": False,
            "selected_seed": selected_seed,
            "selected_adapter_sha256": seed_results[str(selected_seed)][
                "adapter_sha256"
            ],
        },
        "controls_deferred_until_positive_correct_cloud_direction": [
            "coordinate_shuffle",
            "semantic_shuffle",
            "wrong_scene",
        ],
        "claim_scope": (
            "checkpoint-selected official-HM3D-train scene-disjoint direction gate; "
            "independent closed-loop ObjectNav evidence pending"
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    result = aggregate(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(0 if result["passed"] else 3)


if __name__ == "__main__":
    main()
