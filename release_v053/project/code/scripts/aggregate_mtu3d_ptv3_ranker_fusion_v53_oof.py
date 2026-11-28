#!/usr/bin/env python3
"""Aggregate scene-OOF v44 bridge effects for all predeclared seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


CONTROL_SEED = 2026081702
BOOTSTRAP_SAMPLES = 5000
CONDITIONS = (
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
PRIMARY = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "ptv3_backbone_zero",
)


def interval(values: np.ndarray, seed: int) -> dict[str, float | int | str]:
    generator = np.random.default_rng(seed)
    indices = generator.integers(
        0, len(values), size=(BOOTSTRAP_SAMPLES, len(values))
    )
    samples = values[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {
        "low": float(low),
        "high": float(high),
        "samples": BOOTSTRAP_SAMPLES,
        "unit": "scene_mean",
    }


def paired_effect(
    correct: list[dict[str, Any]],
    comparison: list[dict[str, Any]],
    *,
    seed: int,
) -> dict[str, Any]:
    good = {str(row["identity"]): row for row in correct}
    bad = {str(row["identity"]): row for row in comparison}
    if set(good) != set(bad):
        raise RuntimeError("v44 OOF conditions have different identities")
    by_scene: dict[str, list[tuple[float, float, float, float]]] = {}
    for identity in sorted(good):
        first, second = good[identity], bad[identity]
        if first["scene"] != second["scene"]:
            raise RuntimeError("v44 OOF paired scene drift")
        by_scene.setdefault(str(first["scene"]), []).append(
            (
                float(second["loss"] - first["loss"]),
                float(first["ground_correct"] - second["ground_correct"]),
                float(first["joint_correct"] - second["joint_correct"]),
                float(
                    first["ground_prediction"] != second["ground_prediction"]
                    or first["decision_prediction"]
                    != second["decision_prediction"]
                ),
            )
        )
    values = np.asarray(
        [
            np.asarray(by_scene[scene], dtype=np.float64).mean(axis=0)
            for scene in sorted(by_scene)
        ]
    )
    return {
        "scene_count": len(values),
        "loss_advantage": float(values[:, 0].mean()),
        "loss_advantage_scene_bootstrap_ci95": interval(values[:, 0], seed),
        "ground_gain": float(values[:, 1].mean()),
        "ground_gain_scene_bootstrap_ci95": interval(values[:, 1], seed + 1),
        "joint_gain": float(values[:, 2].mean()),
        "joint_gain_scene_bootstrap_ci95": interval(values[:, 2], seed + 2),
        "prediction_change_rate": float(values[:, 3].mean()),
        "prediction_change_scene_bootstrap_ci95": interval(
            values[:, 3], seed + 3
        ),
    }


def load_fold(
    path: Path, task: str = "objectnav"
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    report = json.loads((path / "training_report.json").read_text(encoding="utf-8"))
    if task == "vlnce":
        if report.get("schema") != (
            "nav3r-mtu3d-ptv3-instruction-ranker-bridge-training/v60"
        ) or report.get("fusion_mode") != "instruction_v60":
            raise RuntimeError("VLN OOF fold is not a v60 instruction bridge")
    records = {condition: [] for condition in CONDITIONS}
    records_path = Path(report["final_causal_records"]["path"])
    if not records_path.is_file():
        records_path = path / "final_causal_records.jsonl"
    with records_path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            condition = str(row.pop("condition"))
            if condition not in records:
                raise RuntimeError(f"unknown v44 OOF condition: {condition}")
            records[condition].append(row)
    if any(not values for values in records.values()):
        raise RuntimeError("v44 OOF fold lacks one causal condition")
    return report, records


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "record_count": len(records),
        "scene_count": len({str(row["scene"]) for row in records}),
        "mean_loss": float(np.mean([float(row["loss"]) for row in records])),
        "ground_accuracy": float(
            np.mean([float(row["ground_correct"]) for row in records])
        ),
        "decision_accuracy": float(
            np.mean([float(row["decision_correct"]) for row in records])
        ),
        "joint_accuracy": float(
            np.mean([float(row["joint_correct"]) for row in records])
        ),
    }


def aggregate_seed(
    root: Path, seed: int, fold_count: int, task: str = "objectnav"
) -> dict[str, Any]:
    combined = {condition: [] for condition in CONDITIONS}
    external_sets = []
    universe = None
    fold_audits = []
    for fold in range(fold_count):
        report, records = load_fold(
            root / f"seed{seed}" / f"fold{fold}", task
        )
        protocol = report["split_protocol"]
        current_universe = (
            set(report["training_scenes"])
            | set(report["selection_scenes"])
            | set(report["external_scenes"])
        )
        if universe is None:
            universe = current_universe
        elif current_universe != universe:
            raise RuntimeError("v44 OOF folds use different scene universes")
        external = set(report["external_scenes"])
        external_sets.append(external)
        for condition in CONDITIONS:
            combined[condition].extend(records[condition])
        fold_audits.append(
            {
                "fold": fold,
                "reported_fold": int(protocol["fold_index"]),
                "status": str(report["status"]),
                "final_role": str(report["final_causal_evaluation_role"]),
                "controls_not_used": (
                    report["controls_used_for_training"] is False
                    and report["controls_used_for_checkpoint_selection"] is False
                ),
                "external_not_used": (
                    report["external_used_for_training_or_checkpoint_selection"]
                    is False
                ),
                "frozen_integrity": all(report["frozen_integrity"].values()),
                "causal_gate": bool(
                    report["final_causal_evaluation"]["strict_bridge_gate"][
                        "passed"
                    ]
                ),
            }
        )
    assert universe is not None
    external_union = set().union(*external_sets)
    conditions = {
        condition: summarize(records) for condition, records in combined.items()
    }
    paired = {
        condition: paired_effect(
            combined["correct"],
            combined[condition],
            seed=CONTROL_SEED + seed * 100 + index * 10,
        )
        for index, condition in enumerate(
            ("baseline", *CONDITIONS[2:]), start=1
        )
    }
    baseline_by_id = {
        str(row["identity"]): row for row in combined["baseline"]
    }
    zero_exact = all(
        np.array_equal(
            np.asarray(row["valid_ground_logits"], dtype=np.float64),
            np.asarray(baseline_by_id[str(row["identity"])]["valid_ground_logits"]),
        )
        and np.array_equal(
            np.asarray(row["decision_logits"], dtype=np.float64),
            np.asarray(baseline_by_id[str(row["identity"])]["decision_logits"]),
        )
        for row in combined["ptv3_backbone_zero"]
    )
    correct = conditions["correct"]
    baseline = conditions["baseline"]
    gates = {
        "five_external_folds_scene_disjoint_and_exhaustive": (
            sum(map(len, external_sets)) == len(external_union)
            and external_union == universe
        ),
        "all_fold_audits_passed": all(
            row["fold"] == row["reported_fold"]
            and row["status"] == "pass"
            and row["final_role"] == "external_scene_fold"
            and row["controls_not_used"]
            and row["external_not_used"]
            and row["frozen_integrity"]
            and row["causal_gate"]
            for row in fold_audits
        ),
        "correct_ground_gain_at_least_1pp_over_baseline": (
            correct["ground_accuracy"] - baseline["ground_accuracy"] >= 0.01
        ),
        "correct_joint_gain_at_least_half_pp_over_baseline": (
            correct["joint_accuracy"] - baseline["joint_accuracy"] >= 0.005
        ),
        "correct_loss_advantage_ci_low_above_zero_vs_baseline": (
            paired["baseline"]["loss_advantage_scene_bootstrap_ci95"]["low"]
            > 0.0
        ),
        "correct_ground_gain_at_least_1pp_primary_controls": all(
            correct["ground_accuracy"] - conditions[name]["ground_accuracy"]
            >= 0.01
            for name in PRIMARY
        ),
        "correct_ground_gain_at_least_half_pp_coordinate_semantic_shuffle": all(
            correct["ground_accuracy"] - conditions[name]["ground_accuracy"]
            >= 0.005
            for name in ("coordinate_shuffle", "semantic_shuffle")
        ),
        "primary_loss_advantage_scene_ci_low_above_zero": all(
            paired[name]["loss_advantage_scene_bootstrap_ci95"]["low"] > 0.0
            for name in PRIMARY
        ),
        "primary_prediction_change_at_least_5pct": all(
            paired[name]["prediction_change_rate"] >= 0.05 for name in PRIMARY
        ),
        "ptv3_zero_logits_exact_cached_baseline": zero_exact,
    }
    return {
        "seed": seed,
        "status": "pass" if all(gates.values()) else "fail",
        "scene_count": len(universe),
        "record_count": len(combined["correct"]),
        "conditions": conditions,
        "paired_causal_effects": paired,
        "gates": gates,
        "fold_audits": fold_audits,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--seed", type=int, action="append", required=True)
    parser.add_argument("--fold-count", type=int, default=5)
    parser.add_argument("--task", choices=("objectnav", "vlnce"), default="objectnav")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    seeds = {
        str(seed): aggregate_seed(args.root, seed, args.fold_count, args.task)
        for seed in args.seed
    }
    gates = {
        "exact_three_predeclared_seeds": sorted(args.seed) == [42, 123, 777],
        "every_seed_passed_scene_oof_bridge_gate": all(
            value["status"] == "pass" for value in seeds.values()
        ),
    }
    output = {
        "schema": (
            "nav3r-mtu3d-ptv3-ranker-bridge-scene-oof/v53"
            if args.task == "objectnav"
            else "nav3r-mtu3d-ptv3-instruction-bridge-scene-oof/v60"
        ),
        "status": "pass" if all(gates.values()) else "fail",
        "task": args.task,
        "official_train_split_only": True,
        "formal_validation_touched": False,
        "controls_or_external_used_for_optimization_or_selection": False,
        "seeds": seeds,
        "gates": gates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if output["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
