#!/usr/bin/env python3
"""Aggregate fixed five-fold v40 train-scene OOF predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.probe_frozen_ptv3_candidate_information_v32 import BOOTSTRAP_SAMPLES
from scripts.probe_frozen_ptv3_mtu3d_complementarity_v35 import (
    MIN_ABSOLUTE_LOSS_MARGIN,
    MIN_CONTROL_FRACTION,
    MIN_GROUND_GAIN_BASELINE,
    MIN_GROUND_GAIN_CONTROL,
    MIN_JOINT_GAIN_BASELINE,
    MIN_JOINT_GAIN_CONTROL,
    MIN_PREDICTION_CHANGE,
)


CONTROL_NAMES = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _records(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _condition(records: list[dict[str, Any]], name: str) -> dict[str, Any]:
    values = [row["conditions"][name] for row in records]
    return {
        "sample_count": len(values),
        "scene_count": len({row["scene"] for row in records}),
        "mean_loss": float(np.mean([value["loss"] for value in values])),
        "ground_accuracy": float(
            np.mean([value["ground_correct"] for value in values])
        ),
        "joint_accuracy": float(
            np.mean([value["joint_correct"] for value in values])
        ),
    }


def _paired(
    records: list[dict[str, Any]], good: str, bad: str, *, seed: int
) -> dict[str, Any]:
    scene_loss: dict[str, list[float]] = {}
    ground_gain = []
    joint_gain = []
    changed = []
    for row in records:
        correct = row["conditions"][good]
        control = row["conditions"][bad]
        scene_loss.setdefault(str(row["scene"]), []).append(
            float(control["loss"]) - float(correct["loss"])
        )
        ground_gain.append(
            int(correct["ground_correct"]) - int(control["ground_correct"])
        )
        joint_gain.append(
            int(correct["joint_correct"]) - int(control["joint_correct"])
        )
        changed.append(
            int(correct["ground_prediction"] != control["ground_prediction"])
        )
    scene_means = np.asarray(
        [np.mean(scene_loss[scene]) for scene in sorted(scene_loss)], dtype=np.float64
    )
    rng = np.random.default_rng(int(seed))
    samples = scene_means[
        rng.integers(0, len(scene_means), size=(BOOTSTRAP_SAMPLES, len(scene_means)))
    ].mean(axis=1)
    return {
        "count": len(records),
        "scene_count": len(scene_means),
        "loss_margin_positive_means_correct_better": float(scene_means.mean()),
        "loss_margin_scene_bootstrap_ci95": {
            "low": float(np.quantile(samples, 0.025)),
            "high": float(np.quantile(samples, 0.975)),
            "samples": BOOTSTRAP_SAMPLES,
            "unit": "scene_mean",
        },
        "ground_accuracy_gain": float(np.mean(ground_gain)),
        "joint_accuracy_gain": float(np.mean(joint_gain)),
        "ground_prediction_change_rate": float(np.mean(changed)),
    }


def main() -> None:
    args = parse_args()
    if len(args.report) != 5:
        raise ValueError("v40 OOF aggregation requires exactly five folds")
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.report]
    expected_schema = (
        "nav3r-threeway-decision-coupled-confidence-arbitration-diagnostic/v40"
    )
    if any(report.get("schema") != expected_schema for report in reports):
        raise ValueError("v40 OOF report schema mismatch")
    fold_indices = [int(report["oof_protocol"]["fold_index"]) for report in reports]
    if sorted(fold_indices) != list(range(5)):
        raise ValueError("v40 OOF reports do not cover folds 0..4 exactly once")
    records = []
    fold_summaries = []
    external_scene_sets = []
    for source_path, report in zip(args.report, reports):
        path = Path(report["external_records"])
        if not path.exists():
            path = source_path.parent / path.name
        fold_records = _records(path)
        records.extend(fold_records)
        external_scene_sets.append({row["scene"] for row in fold_records})
        fold_summaries.append(
            {
                "fold_index": report["oof_protocol"]["fold_index"],
                "record_count": len(fold_records),
                "scene_count": len(external_scene_sets[-1]),
                "threshold": report["gate"]["threshold"],
                "correct_vs_baseline_ground_gain": report["paired_effects"][
                    "correct_vs_baseline"
                ]["ground_accuracy_gain"],
                "correct_vs_baseline_joint_gain": report["paired_effects"][
                    "correct_vs_baseline"
                ]["joint_accuracy_gain"],
            }
        )
    if any(
        external_scene_sets[left] & external_scene_sets[right]
        for left in range(5)
        for right in range(left + 1, 5)
    ):
        raise RuntimeError("OOF external scenes overlap across folds")
    identities = [row["identity"] for row in records]
    if len(set(identities)) != len(identities):
        raise RuntimeError("OOF decision identities repeat across folds")

    condition_names = ("baseline", "correct", *CONTROL_NAMES)
    conditions = {name: _condition(records, name) for name in condition_names}
    effects = {
        "correct_vs_baseline": _paired(records, "correct", "baseline", seed=2026081601)
    }
    for offset, name in enumerate(CONTROL_NAMES, start=1):
        effects[f"correct_vs_{name}"] = _paired(
            records, "correct", name, seed=2026081601 + offset
        )
    baseline_gain = conditions["baseline"]["mean_loss"] - conditions["correct"][
        "mean_loss"
    ]
    required_margin = max(
        MIN_ABSOLUTE_LOSS_MARGIN, MIN_CONTROL_FRACTION * max(baseline_gain, 0.0)
    )
    strict = {
        "ground_gain_over_baseline_at_least_2pp": (
            effects["correct_vs_baseline"]["ground_accuracy_gain"]
            >= MIN_GROUND_GAIN_BASELINE
        ),
        "joint_gain_over_baseline_at_least_0p5pp": (
            effects["correct_vs_baseline"]["joint_accuracy_gain"]
            >= MIN_JOINT_GAIN_BASELINE
        ),
        "ground_prediction_change_rate_at_least_3pct": (
            effects["correct_vs_baseline"]["ground_prediction_change_rate"]
            >= MIN_PREDICTION_CHANGE
        ),
        "correct_loss_margin_material_vs_every_control": all(
            conditions[name]["mean_loss"] - conditions["correct"]["mean_loss"]
            >= required_margin
            for name in CONTROL_NAMES
        ),
        "correct_ground_gain_at_least_1pp_vs_every_control": all(
            effects[f"correct_vs_{name}"]["ground_accuracy_gain"]
            >= MIN_GROUND_GAIN_CONTROL
            for name in CONTROL_NAMES
        ),
        "correct_joint_gain_at_least_0p5pp_vs_every_control": all(
            effects[f"correct_vs_{name}"]["joint_accuracy_gain"]
            >= MIN_JOINT_GAIN_CONTROL
            for name in CONTROL_NAMES
        ),
        "scene_bootstrap_loss_margin_low_above_zero_every_control": all(
            effects[f"correct_vs_{name}"]["loss_margin_scene_bootstrap_ci95"]["low"]
            > 0.0
            for name in CONTROL_NAMES
        ),
        "scene_bootstrap_loss_gain_low_above_zero_vs_baseline": (
            effects["correct_vs_baseline"]["loss_margin_scene_bootstrap_ci95"]["low"]
            > 0.0
        ),
        "ground_gain_positive_in_at_least_four_of_five_folds": (
            sum(value["correct_vs_baseline_ground_gain"] > 0 for value in fold_summaries)
            >= 4
        ),
        "joint_gain_positive_in_at_least_four_of_five_folds": (
            sum(value["correct_vs_baseline_joint_gain"] > 0 for value in fold_summaries)
            >= 4
        ),
    }
    strict["passed"] = all(strict.values())
    result = {
        "schema": "nav3r-five-fold-oof-decision-coupled-arbitration/v40",
        "status": "complete",
        "official_hm3d_train_only": True,
        "final_validation_touched": False,
        "architecture_and_hyperparameters_frozen_before_oof": True,
        "fold_count": 5,
        "record_count": len(records),
        "external_scene_count": len(set().union(*external_scene_sets)),
        "external_scene_overlap_count": 0,
        "folds": sorted(fold_summaries, key=lambda value: value["fold_index"]),
        "conditions": conditions,
        "paired_effects": effects,
        "required_control_loss_margin": required_margin,
        "predeclared_gate": strict,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
