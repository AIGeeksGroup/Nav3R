#!/usr/bin/env python3
"""Aggregate the preregistered three-seed v152 HM3D-train causal gate."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
from typing import Any, Mapping


EXPECTED_SEEDS = (42, 123, 777)
EXPECTED_SCHEMA = (
    "nav3r-mtu3d-ptv3-conservative-advantage-query-fusion-training/v152"
)
EXPECTED_CONDITIONS = (
    "baseline",
    "correct",
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
)
METRICS = (
    "mean_loss",
    "ground_accuracy",
    "decision_accuracy",
    "joint_accuracy",
    "global_any_positive_ground_accuracy",
    "class_restricted_any_positive_ground_accuracy",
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
    return {
        "schema": report.get("schema"),
        "fusion_mode": report.get("fusion_mode"),
        "teacher_label_sha256": report.get("teacher_label_sha256"),
        "teacher_label_file_sha256": report.get("teacher_label_file_sha256"),
        "teacher_label_schemas": report.get("teacher_label_schemas"),
        "split_protocol": report.get("split_protocol"),
        "training_hyperparameters": report.get("training_hyperparameters"),
        "predeclared_thresholds": report.get("predeclared_thresholds"),
        "selection_scenes": report.get("selection_scenes"),
        "shared_task_adapter_checkpoint_sha256": report.get(
            "shared_task_adapter_checkpoint_sha256"
        ),
        "shared_task_report_sha256": report.get("shared_task_report_sha256"),
        "official_hm3d_train_only": report.get("official_hm3d_train_only"),
        "formal_hm3d_validation_touched": report.get(
            "formal_hm3d_validation_touched"
        ),
        "controls_used_for_checkpoint_selection": report.get(
            "controls_used_for_checkpoint_selection"
        ),
        "controls_evaluated_only_after_checkpoint_freeze": report.get(
            "controls_evaluated_only_after_checkpoint_freeze"
        ),
    }


def aggregate(reports: list[tuple[Path, Mapping[str, Any]]]) -> dict[str, Any]:
    by_seed: dict[int, tuple[Path, Mapping[str, Any]]] = {}
    failures: list[str] = []
    for path, report in reports:
        seed = int(report.get("seed", -1))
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
        causal = report.get("final_causal_evaluation") or {}
        conditions = causal.get("conditions") or {}
        strict = causal.get("strict_bridge_gate") or {}
        frozen = report.get("frozen_integrity") or {}
        overall = report.get("overall_gates") or {}
        seed_failures: list[str] = []
        if report.get("schema") != EXPECTED_SCHEMA:
            seed_failures.append("schema")
        if report.get("status") != "pass":
            seed_failures.append("status")
        if tuple(conditions) != EXPECTED_CONDITIONS:
            seed_failures.append("condition_order_or_set")
        if strict.get("passed") is not True or any(
            value is not True for key, value in strict.items() if key != "passed"
        ):
            seed_failures.append("strict_bridge_gate")
        if not frozen or any(value is not True for value in frozen.values()):
            seed_failures.append("frozen_integrity")
        for key in (
            "cached_baseline_exact_on_selection",
            "frozen_integrity_passed",
            "causal_bridge_gate_passed",
            "selection_and_external_controls_not_used_for_checkpoint_selection",
            "control_protocol_passed",
            "external_not_used_for_training_or_checkpoint_selection",
        ):
            if overall.get(key) is not True:
                seed_failures.append(f"overall:{key}")
        if report.get("formal_hm3d_validation_touched") is not False:
            seed_failures.append("formal_hm3d_validation_touched")
        if report.get("controls_used_for_checkpoint_selection") is not False:
            seed_failures.append("controls_used_for_checkpoint_selection")
        source = report.get("point_ranker_causal_specificity_gate") or {}
        if not (
            source.get("passed") is True
            or source.get("remediated_by_v152_train_only_hard_negative_gate") is True
        ):
            seed_failures.append("source_specificity_not_passed_or_remediated")
        failures.extend(f"seed{seed}:{value}" for value in seed_failures)
        per_seed[str(seed)] = {
            "report": str(path.resolve()),
            "report_sha256": sha256_file(path),
            "adapter_checkpoint": report.get("adapter_checkpoint"),
            "adapter_checkpoint_sha256": report.get("adapter_checkpoint_sha256"),
            "best_step": report.get("best_step"),
            "strict_bridge_gate": strict,
            "conditions": conditions,
            "paired_causal_effects": causal.get("paired_causal_effects"),
            "failures": seed_failures,
        }

    condition_aggregate: dict[str, Any] = {}
    paired_aggregate: dict[str, Any] = {}
    if not any(value.startswith("seed_set:") for value in failures):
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
        for condition in ("baseline", *EXPECTED_CONDITIONS[2:]):
            effects = [
                per_seed[str(seed)]["paired_causal_effects"][condition]
                for seed in EXPECTED_SEEDS
            ]
            paired_aggregate[condition] = {
                "mean_correct_loss_advantage": mean_std(
                    [float(value["mean_correct_loss_advantage"]) for value in effects]
                ),
                "prediction_change_rate": mean_std(
                    [float(value["prediction_change_rate"]) for value in effects]
                ),
                "each_seed_ci95_low_above_zero": all(
                    float(value["loss_advantage_scene_bootstrap_ci95"]["low"])
                    > 0.0
                    for value in effects
                ),
            }

    return {
        "schema": "nav3r-objectnav-v152-three-seed-train-heldout-gate/v1",
        "status": "pass" if not failures else "fail",
        "expected_seeds": list(EXPECTED_SEEDS),
        "protocol_identity": reference_identity,
        "all_three_seed_strict_gates_passed": not failures,
        "formal_hm3d_validation_touched": False,
        "per_seed": per_seed,
        "condition_mean_std": condition_aggregate,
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
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": output["status"], "output": str(args.output)}))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
