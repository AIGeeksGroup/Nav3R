#!/usr/bin/env python3
"""Aggregate scene-out-of-fold v43 point-ranker causal controls over seeds."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


CONTROL_SEED = 2026081601
BOOTSTRAP_SAMPLES = 5000
CONTROLS = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
    "semantic_zero",
    "coordinate_shuffle",
    "semantic_shuffle",
    "ptv3_backbone_zero",
)
PRIMARY = (
    "candidate_binding_shuffle",
    "wrong_scene_1",
    "wrong_scene_2",
    "wrong_scene_3",
)


def interval(values: np.ndarray, *, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(
        0, len(values), size=(BOOTSTRAP_SAMPLES, len(values))
    )
    samples = values[indices].mean(axis=1)
    return {
        "low": float(np.quantile(samples, 0.025)),
        "high": float(np.quantile(samples, 0.975)),
        "samples": BOOTSTRAP_SAMPLES,
        "unit": "scene_mean",
    }


def paired_effect(
    correct: list[dict[str, Any]], control: list[dict[str, Any]], *, seed: int
) -> dict[str, Any]:
    good_by_id = {str(row["identity"]): row for row in correct}
    bad_by_id = {str(row["identity"]): row for row in control}
    if set(good_by_id) != set(bad_by_id):
        raise RuntimeError("OOF conditions have different decision identities")
    by_scene: dict[str, list[tuple[float, float, float, float]]] = {}
    for identity in sorted(good_by_id):
        good = good_by_id[identity]
        bad = bad_by_id[identity]
        if good["scene"] != bad["scene"]:
            raise RuntimeError("OOF paired record scene drift")
        good_logits = np.asarray(good["valid_logits"], dtype=np.float64)
        bad_logits = np.asarray(bad["valid_logits"], dtype=np.float64)
        if good_logits.shape != bad_logits.shape or not good_logits.size:
            raise RuntimeError("OOF paired candidate logits do not align")
        by_scene.setdefault(str(good["scene"]), []).append(
            (
                float(bad["loss"] - good["loss"]),
                float(good["correct"] - bad["correct"]),
                float(good["prediction"] != bad["prediction"]),
                float(np.max(np.abs(good_logits - bad_logits))),
            )
        )
    scenes = sorted(by_scene)
    values = np.asarray(
        [np.asarray(by_scene[scene], dtype=np.float64).mean(axis=0) for scene in scenes]
    )
    return {
        "scene_count": len(scenes),
        "loss_margin": float(values[:, 0].mean()),
        "loss_margin_scene_bootstrap_ci95": interval(values[:, 0], seed=seed),
        "top1_gain": float(values[:, 1].mean()),
        "top1_gain_scene_bootstrap_ci95": interval(values[:, 1], seed=seed + 1),
        "prediction_change_rate": float(values[:, 2].mean()),
        "prediction_change_scene_bootstrap_ci95": interval(
            values[:, 2], seed=seed + 2
        ),
        "mean_paired_max_abs_logit_delta": float(values[:, 3].mean()),
        "logit_delta_scene_bootstrap_ci95": interval(values[:, 3], seed=seed + 3),
    }


def load_fold(
    path: Path, task: str = "objectnav"
) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    report = json.loads((path / "training_report.json").read_text(encoding="utf-8"))
    if task == "vlnce":
        if report.get("schema") != (
            "nav3r-candidate-local-ptv3-instruction-token-ranker-training/v59"
        ) or report.get("goal_mode") != "frozen_mtu3d_prompt":
            raise RuntimeError("VLN OOF fold is not a v59 instruction ranker")
    records = {name: [] for name in ("correct", *CONTROLS)}
    with (path / "external_records.jsonl").open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            records[str(row.pop("condition"))].append(row)
    return report, records


def aggregate_seed(
    root: Path, seed: int, fold_count: int, task: str = "objectnav"
) -> dict[str, Any]:
    combined = {name: [] for name in ("correct", *CONTROLS)}
    external_scene_sets = []
    full_scene_reference = None
    fold_audits = []
    for fold in range(fold_count):
        report, records = load_fold(
            root / f"seed{seed}" / f"fold{fold}", task
        )
        protocol = report["split_protocol"]
        all_scenes = set(report["training_scenes"]) | set(
            report["selection_scenes"]
        ) | set(report["external_scenes"])
        if full_scene_reference is None:
            full_scene_reference = all_scenes
        elif all_scenes != full_scene_reference:
            raise RuntimeError("OOF folds do not cover the same train scene universe")
        external = set(report["external_scenes"])
        external_scene_sets.append(external)
        for name in combined:
            combined[name].extend(records[name])
        fold_audits.append(
            {
                "fold": fold,
                "reported_fold": int(protocol["fold_index"]),
                "external_scene_count": len(external),
                "best_selection_gate_passed": bool(
                    report["best_selection"]["strict_information_gate"]["passed"]
                ),
                "external_not_used_for_optimization": (
                    report["external_used_for_optimization_or_checkpoint_selection"]
                    is False
                ),
                "optimizer_steps": int(report["optimizer_steps"]),
                "nonzero_gradient_steps": int(
                    report["nonzero_ranker_gradient_steps"]
                ),
                "state_changed": bool(
                    report["selected_ranker_state_changed_from_initialization"]
                ),
            }
        )
    assert full_scene_reference is not None
    external_union = set().union(*external_scene_sets)
    disjoint_external = sum(map(len, external_scene_sets)) == len(external_union)
    conditions = {}
    for name, rows in combined.items():
        conditions[name] = {
            "record_count": len(rows),
            "scene_count": len({str(row["scene"]) for row in rows}),
            "mean_loss": float(np.mean([float(row["loss"]) for row in rows])),
            "top1_accuracy": float(
                np.mean([float(row["correct"]) for row in rows])
            ),
        }
    paired = {
        name: paired_effect(
            combined["correct"],
            combined[name],
            seed=CONTROL_SEED + seed * 100 + index * 10,
        )
        for index, name in enumerate(CONTROLS, start=1)
    }
    correct_rows = combined["correct"]
    chance = float(
        np.mean([1.0 / max(len(row["valid_logits"]), 1) for row in correct_rows])
    )
    zero_exact = all(
        np.array_equal(
            np.asarray(row["valid_logits"], dtype=np.float64),
            np.zeros(len(row["valid_logits"]), dtype=np.float64),
        )
        for row in combined["ptv3_backbone_zero"]
    )
    gates = {
        "five_external_folds_scene_disjoint_and_exhaustive": (
            disjoint_external and external_union == full_scene_reference
        ),
        "all_fold_training_audits_passed": all(
            value["reported_fold"] == value["fold"]
            and value["best_selection_gate_passed"]
            and value["external_not_used_for_optimization"]
            and value["optimizer_steps"] > 0
            and value["nonzero_gradient_steps"] > 0
            and value["state_changed"]
            for value in fold_audits
        ),
        "correct_top1_at_least_15pct_or_2x_chance": (
            conditions["correct"]["top1_accuracy"] >= max(0.15, 2.0 * chance)
        ),
        "correct_top1_gain_at_least_3pp_primary_controls": all(
            conditions["correct"]["top1_accuracy"]
            - conditions[name]["top1_accuracy"]
            >= 0.03
            for name in PRIMARY
        ),
        "correct_top1_gain_at_least_1pp_coordinate_semantic_shuffle": all(
            conditions["correct"]["top1_accuracy"]
            - conditions[name]["top1_accuracy"]
            >= 0.01
            for name in ("coordinate_shuffle", "semantic_shuffle")
        ),
        "primary_loss_margin_scene_ci_low_above_zero": all(
            paired[name]["loss_margin_scene_bootstrap_ci95"]["low"] > 0.0
            for name in PRIMARY
        ),
        "primary_prediction_change_at_least_10pct": all(
            paired[name]["prediction_change_rate"] >= 0.10 for name in PRIMARY
        ),
        "correct_top1_gain_at_least_3pp_ptv3_zero": (
            conditions["correct"]["top1_accuracy"]
            - conditions["ptv3_backbone_zero"]["top1_accuracy"]
            >= 0.03
        ),
        "ptv3_zero_logits_exact_zero": zero_exact,
    }
    return {
        "seed": seed,
        "status": "pass" if all(gates.values()) else "fail",
        "scene_count": len(full_scene_reference),
        "record_count": len(correct_rows),
        "uniform_expected_top1_chance": chance,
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
    results = {
        str(seed): aggregate_seed(args.root, seed, args.fold_count, args.task)
        for seed in args.seed
    }
    gates = {
        "exact_three_predeclared_seeds": sorted(args.seed) == [42, 123, 777],
        "every_seed_passed_scene_oof_causal_gate": all(
            value["status"] == "pass" for value in results.values()
        ),
    }
    output = {
        "schema": (
            "nav3r-ptv3-candidate-ranker-scene-oof/v50"
            if args.task == "objectnav"
            else "nav3r-ptv3-instruction-ranker-scene-oof/v59"
        ),
        "status": "pass" if all(gates.values()) else "fail",
        "task": args.task,
        "official_train_split_only": True,
        "formal_validation_touched": False,
        "checkpoint_selection_uses_external_or_controls": False,
        "seeds": results,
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
