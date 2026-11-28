#!/usr/bin/env python3
"""Aggregate five scene-external v31 token-attention reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping


CONTROL_NAMES = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)
MIN_GROUND_GAIN_BASELINE = 0.02
MIN_JOINT_GAIN_BASELINE = 0.005
MIN_GROUND_GAIN_CONTROL = 0.01
MIN_JOINT_GAIN_CONTROL = 0.005
MIN_ABSOLUTE_LOSS_MARGIN = 0.01
MIN_CONTROL_FRACTION = 0.20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _weighted(values: list[tuple[float, int]]) -> float:
    count = sum(weight for _, weight in values)
    if count < 1:
        raise ValueError("cannot aggregate zero external decisions")
    return sum(value * weight for value, weight in values) / count


def aggregate_reports(reports: list[Mapping[str, Any]]) -> dict[str, Any]:
    if len(reports) != 5:
        raise ValueError("v31 OOF aggregation requires exactly five reports")
    by_fold: dict[int, Mapping[str, Any]] = {}
    all_external_scenes: set[str] = set()
    overlap_count = 0
    for report in reports:
        if report.get("schema") != "nav3r-online-candidate-local-training/v31":
            raise ValueError("unexpected v31 OOF report schema")
        protocol = report.get("split_audit", {}).get("oof_protocol")
        if not isinstance(protocol, Mapping) or protocol.get("fold_count") != 5:
            raise ValueError("report lacks the fixed five-fold OOF protocol")
        fold = int(protocol["fold_index"])
        if fold in by_fold:
            raise ValueError("duplicate OOF fold")
        if report.get("external_metrics_used_for_optimization_or_checkpoint_selection"):
            raise ValueError("external fold leaked into optimization or selection")
        if report.get("external_metrics") is None:
            raise ValueError("OOF report lacks external metrics")
        scenes = set(report["split_audit"]["external_scenes"])
        overlap_count += len(all_external_scenes & scenes)
        all_external_scenes.update(scenes)
        by_fold[fold] = report
    if sorted(by_fold) != list(range(5)):
        raise ValueError("OOF folds must be exactly 0..4")
    if overlap_count or len(all_external_scenes) != 120:
        raise ValueError("external OOF scenes must cover 120 unique scenes")

    condition_names = ("baseline", "correct", *CONTROL_NAMES)
    pooled_conditions: dict[str, dict[str, float | int]] = {}
    for name in condition_names:
        conditions = [by_fold[index]["external_metrics"]["conditions"][name] for index in range(5)]
        counts = [int(value["sample_count"]) for value in conditions]
        pooled_conditions[name] = {
            "sample_count": sum(counts),
            "mean_loss": _weighted(
                [(float(value["mean_loss"]), count) for value, count in zip(conditions, counts)]
            ),
            "ground_accuracy": _weighted(
                [(float(value["ground_accuracy"]), count) for value, count in zip(conditions, counts)]
            ),
            "decision_accuracy": _weighted(
                [(float(value["decision_accuracy"]), count) for value, count in zip(conditions, counts)]
            ),
            "joint_accuracy": _weighted(
                [(float(value["joint_accuracy"]), count) for value, count in zip(conditions, counts)]
            ),
        }

    comparison_names = ("baseline", *CONTROL_NAMES)
    pooled_effects: dict[str, dict[str, float | int]] = {}
    fold_evidence: dict[str, list[dict[str, Any]]] = {}
    for name in comparison_names:
        key = f"correct_vs_{name}"
        values = [by_fold[index]["external_metrics"]["paired_causal_effects"][key] for index in range(5)]
        counts = [int(value["count"]) for value in values]
        pooled_effects[key] = {
            "count": sum(counts),
            "loss_margin_positive_means_correct_better": _weighted(
                [(float(value["loss_margin_positive_means_correct_better"]), count) for value, count in zip(values, counts)]
            ),
            "ground_accuracy_gain": _weighted(
                [(float(value["ground_accuracy_gain"]), count) for value, count in zip(values, counts)]
            ),
            "joint_accuracy_gain": _weighted(
                [(float(value["joint_accuracy_gain"]), count) for value, count in zip(values, counts)]
            ),
            "ground_prediction_change_rate": _weighted(
                [(float(value["ground_prediction_change_rate"]), count) for value, count in zip(values, counts)]
            ),
        }
        fold_evidence[key] = [
            {
                "fold_index": fold,
                "count": int(value["count"]),
                "loss_margin": float(value["loss_margin_positive_means_correct_better"]),
                "loss_margin_ci95": value["loss_margin_scene_bootstrap_ci95"],
                "ground_accuracy_gain": float(value["ground_accuracy_gain"]),
                "joint_accuracy_gain": float(value["joint_accuracy_gain"]),
            }
            for fold, value in enumerate(values)
        ]

    baseline_gain = (
        float(pooled_conditions["baseline"]["mean_loss"])
        - float(pooled_conditions["correct"]["mean_loss"])
    )
    required_control_margin = max(
        MIN_ABSOLUTE_LOSS_MARGIN,
        MIN_CONTROL_FRACTION * max(baseline_gain, 0.0),
    )
    fold_ground_positive = sum(
        evidence["ground_accuracy_gain"] > 0
        for evidence in fold_evidence["correct_vs_baseline"]
    )
    fold_joint_positive = sum(
        evidence["joint_accuracy_gain"] > 0
        for evidence in fold_evidence["correct_vs_baseline"]
    )
    gate = {
        "all_frozen_mtu3d_hashes_unchanged": all(
            bool(report.get("frozen_mtu3d_state_bitwise_unchanged"))
            for report in reports
        ),
        "all_external_folds_isolated": all(
            not report.get("external_metrics_used_for_optimization_or_checkpoint_selection")
            for report in reports
        ),
        "no_points_and_ptv3_zero_exact_baseline_every_fold": all(
            report["external_metrics"]["causal_gate"]["strict_point_use_gate"][
                "no_points_is_exact_baseline"
            ]
            and report["external_metrics"]["causal_gate"]["strict_point_use_gate"][
                "ptv3_backbone_zero_is_exact_baseline"
            ]
            for report in reports
        ),
        "pooled_ground_gain_over_baseline_at_least_2pp": (
            pooled_effects["correct_vs_baseline"]["ground_accuracy_gain"]
            >= MIN_GROUND_GAIN_BASELINE
        ),
        "pooled_joint_gain_over_baseline_at_least_0p5pp": (
            pooled_effects["correct_vs_baseline"]["joint_accuracy_gain"]
            >= MIN_JOINT_GAIN_BASELINE
        ),
        "pooled_ground_gain_at_least_1pp_vs_every_control": all(
            pooled_effects[f"correct_vs_{name}"]["ground_accuracy_gain"]
            >= MIN_GROUND_GAIN_CONTROL
            for name in CONTROL_NAMES
        ),
        "pooled_joint_gain_at_least_0p5pp_vs_every_control": all(
            pooled_effects[f"correct_vs_{name}"]["joint_accuracy_gain"]
            >= MIN_JOINT_GAIN_CONTROL
            for name in CONTROL_NAMES
        ),
        "pooled_loss_margin_material_vs_every_control": all(
            pooled_effects[f"correct_vs_{name}"][
                "loss_margin_positive_means_correct_better"
            ]
            >= required_control_margin
            for name in CONTROL_NAMES
        ),
        "ground_gain_positive_in_at_least_four_folds": fold_ground_positive >= 4,
        "joint_gain_positive_in_at_least_four_folds": fold_joint_positive >= 4,
        "loss_ci_low_positive_in_at_least_four_folds_vs_each_control": all(
            sum(evidence["loss_margin_ci95"]["low"] > 0 for evidence in fold_evidence[f"correct_vs_{name}"])
            >= 4
            for name in CONTROL_NAMES
        ),
    }
    gate["passed"] = all(gate.values())
    return {
        "schema": "nav3r-objectnav-v31-token-attention-five-fold-oof/v1",
        "status": "complete",
        "architecture_and_hyperparameters_fixed_before_oof": True,
        "official_hm3d_train_only": True,
        "final_hm3d_validation_touched": False,
        "fold_count": 5,
        "external_scene_count": len(all_external_scenes),
        "external_scene_overlap_count": overlap_count,
        "external_decision_count": int(pooled_conditions["baseline"]["sample_count"]),
        "pooled_conditions": pooled_conditions,
        "pooled_effects": pooled_effects,
        "fold_evidence": fold_evidence,
        "required_control_loss_margin": required_control_margin,
        "predeclared_gate": gate,
    }


def main() -> None:
    args = parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    result = aggregate_reports(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
