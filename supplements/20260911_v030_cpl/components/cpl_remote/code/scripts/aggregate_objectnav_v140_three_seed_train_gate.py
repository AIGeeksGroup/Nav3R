#!/usr/bin/env python3
"""Aggregate the preregistered three-seed v140 HM3D-train causal gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Mapping


EXPECTED_SEEDS = (42, 123, 777)
EXPECTED_SCHEMA = "nav3r-candidate-local-ptv3-hierarchical-multipositive-training/v102"
EXPECTED_VARIANT = "v140_geometric_shell_hierarchical"
EXPECTED_CONDITIONS = (
    "correct",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "ptv3_backbone_zero",
)
PRIMARY_CONTROLS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)
METRICS = ("mean_loss", "top1_accuracy", "type_decision_accuracy", "joint_accuracy")
STRICT_GATE_KEYS = (
    "correct_ground_gain_at_least_3pp_over_primary_controls",
    "correct_type_gain_at_least_3pp_over_primary_controls",
    "correct_joint_gain_at_least_3pp_over_primary_controls",
    "scene_bootstrap_loss_margin_low_above_zero_primary_controls",
    "primary_controls_change_prediction_on_at_least_10pct_states",
    "correct_ground_at_least_2x_class_random_expectation",
    "correct_type_accuracy_at_least_58pct",
    "ptv3_backbone_zero_exact_zero_every_record",
    "ptv3_backbone_zero_exact_type_zero_every_record",
    "correct_ground_gain_at_least_1pp_over_semantic_and_coordinate_shuffle",
    "correct_ground_gain_at_least_3pp_over_ptv3_zero",
    "passed",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def protocol_identity(report: Mapping[str, Any]) -> dict[str, Any]:
    hyperparameters = dict(report.get("hyperparameters") or {})
    hyperparameters.pop("seed", None)
    return {
        "schema": report.get("schema"),
        "ranker_variant": report.get("ranker_variant"),
        "split_protocol": report.get("split_protocol"),
        "hyperparameters_without_seed": hyperparameters,
        "predeclared_thresholds": report.get("predeclared_thresholds"),
        "selection_scenes": report.get("selection_scenes"),
        "training_scenes": report.get("training_scenes"),
        "label_files": report.get("label_files"),
        "model_audit": report.get("model_audit"),
        "checkpoint_selection_objective": report.get(
            "checkpoint_selection_objective"
        ),
        "checkpoint_selection_uses_controls": report.get(
            "checkpoint_selection_uses_controls"
        ),
        "selection_controls_evaluated_only_after_checkpoint_freeze": report.get(
            "selection_controls_evaluated_only_after_checkpoint_freeze"
        ),
        "official_hm3d_train_only": report.get("official_hm3d_train_only"),
        "formal_hm3d_validation_touched": report.get(
            "formal_hm3d_validation_touched"
        ),
    }


def _seed_failures(report: Mapping[str, Any]) -> list[str]:
    failures: list[str] = []
    best = report.get("best_selection") or {}
    conditions = best.get("conditions") or {}
    strict = best.get("strict_information_gate") or {}
    if report.get("schema") != EXPECTED_SCHEMA:
        failures.append("schema")
    if report.get("ranker_variant") != EXPECTED_VARIANT:
        failures.append("ranker_variant")
    if report.get("status") != "complete":
        failures.append("status")
    if tuple(conditions) != EXPECTED_CONDITIONS:
        failures.append("condition_order_or_set")
    if tuple(strict) != STRICT_GATE_KEYS or any(
        strict.get(key) is not True for key in STRICT_GATE_KEYS
    ):
        failures.append("strict_information_gate")
    required_true = (
        "official_hm3d_train_only",
        "official_train_split_only",
        "frozen_cached_ptv3_features_read_only",
        "teacher_labels_used_only_for_supervised_training",
        "selection_controls_evaluated_only_after_checkpoint_freeze",
        "selected_ranker_state_changed_from_initialization",
    )
    for key in required_true:
        if report.get(key) is not True:
            failures.append(key)
    required_false = (
        "formal_hm3d_validation_touched",
        "formal_validation_touched",
        "mtu3d_loaded_or_trained",
        "ptv3_backbone_loaded_or_trained",
        "second_language_model_loaded_or_trained",
        "goal_coordinates_used",
        "teacher_used_to_control_rollout",
        "checkpoint_selection_uses_controls",
        "external_used_for_optimization_or_checkpoint_selection",
    )
    for key in required_false:
        if report.get(key) is not False:
            failures.append(key)
    if int(report.get("optimizer_steps", 0)) < 1:
        failures.append("optimizer_steps")
    if int(report.get("nonzero_ranker_gradient_steps", 0)) < 1:
        failures.append("nonzero_ranker_gradient_steps")
    if best.get("controls_evaluated") is not True:
        failures.append("controls_evaluated")
    if int(best.get("record_count", 0)) < 1:
        failures.append("record_count")
    return failures


def aggregate(reports: list[tuple[Path, Mapping[str, Any]]]) -> dict[str, Any]:
    by_seed: dict[int, tuple[Path, Mapping[str, Any]]] = {}
    failures: list[str] = []
    for path, report in reports:
        seed = int((report.get("hyperparameters") or {}).get("seed", -1))
        if seed in by_seed:
            failures.append(f"duplicate_seed:{seed}")
        by_seed[seed] = (path, report)
    if tuple(sorted(by_seed)) != EXPECTED_SEEDS:
        failures.append(f"seed_set:{sorted(by_seed)}")

    reference_identity = None
    per_seed: dict[str, Any] = {}
    for seed in EXPECTED_SEEDS:
        if seed not in by_seed:
            continue
        path, report = by_seed[seed]
        identity = protocol_identity(report)
        if reference_identity is None:
            reference_identity = identity
        elif identity != reference_identity:
            failures.append(f"protocol_identity_drift:seed{seed}")
        seed_failures = _seed_failures(report)
        failures.extend(f"seed{seed}:{value}" for value in seed_failures)
        best = report.get("best_selection") or {}
        checkpoint = Path(str(report.get("checkpoint", "")))
        checkpoint_sha256 = (
            sha256_file(checkpoint) if checkpoint.is_file() else None
        )
        per_seed[str(seed)] = {
            "report": str(path.resolve()),
            "report_sha256": sha256_file(path),
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha256,
            "best_step": report.get("best_step"),
            "strict_information_gate": best.get("strict_information_gate"),
            "conditions": best.get("conditions"),
            "paired_causal_effects": best.get("paired_causal_effects"),
            "failures": seed_failures,
        }

    condition_aggregate: dict[str, Any] = {}
    paired_aggregate: dict[str, Any] = {}
    wrong_scene_aggregate: dict[str, Any] = {}
    if tuple(sorted(by_seed)) == EXPECTED_SEEDS and all(
        per_seed[str(seed)].get("conditions") for seed in EXPECTED_SEEDS
    ):
        for condition in EXPECTED_CONDITIONS:
            condition_aggregate[condition] = {
                metric: mean_std(
                    [
                        float(per_seed[str(seed)]["conditions"][condition][metric])
                        for seed in EXPECTED_SEEDS
                    ]
                )
                for metric in METRICS
            }
        for condition in EXPECTED_CONDITIONS[1:]:
            effects = [
                per_seed[str(seed)]["paired_causal_effects"][condition]
                for seed in EXPECTED_SEEDS
            ]
            paired_aggregate[condition] = {
                key: mean_std([float(value[key]) for value in effects])
                for key in (
                    "loss_margin_positive_means_correct_better",
                    "top1_gain_positive_means_correct_better",
                    "type_accuracy_gain_positive_means_correct_better",
                    "joint_accuracy_gain_positive_means_correct_better",
                    "prediction_change_rate",
                )
            }
            paired_aggregate[condition]["each_seed_loss_ci95_low_above_zero"] = all(
                float(value["loss_margin_scene_bootstrap_ci95"]["low"]) > 0.0
                for value in effects
            )
        wrong_names = ("wrong_scene_1", "wrong_scene_2", "wrong_scene_3")
        for metric in METRICS:
            per_seed_wrong = [
                statistics.fmean(
                    float(per_seed[str(seed)]["conditions"][name][metric])
                    for name in wrong_names
                )
                for seed in EXPECTED_SEEDS
            ]
            wrong_scene_aggregate[metric] = mean_std(per_seed_wrong)

    return {
        "schema": "nav3r-objectnav-v140-three-seed-train-heldout-gate/v1",
        "status": "pass" if not failures else "fail",
        "expected_seeds": list(EXPECTED_SEEDS),
        "protocol_identity": reference_identity,
        "all_three_seed_strict_gates_passed": not failures,
        "formal_hm3d_validation_touched": False,
        "per_seed": per_seed,
        "condition_mean_std": condition_aggregate,
        "wrong_scene_three_replica_mean_std": wrong_scene_aggregate,
        "paired_effect_mean_std": paired_aggregate,
        "failures": failures,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    reports = [
        (path, json.loads(path.read_text(encoding="utf-8")))
        for path in args.report
    ]
    output = aggregate(reports)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
