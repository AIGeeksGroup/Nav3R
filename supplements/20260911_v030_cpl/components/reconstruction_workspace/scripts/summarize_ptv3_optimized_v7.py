#!/usr/bin/env python3
"""Summarize the fixed v7 PTv3->MTU3D offline OVON experiment panel."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


FULL_TRIALS = (
    "morton_semgrp_v7_bce0_lw1_dec15",
    "formalv7_full_seed123",
    "formalv7_full_seed777",
)
ABLATION_TRIALS = (
    "formalv7_no_confidence_seed42",
    "formalv7_shuffled_seed42",
)
METRICS = (
    "mean_loss",
    "ground_accuracy",
    "ground_top5_accuracy",
    "decision_accuracy",
    "joint_accuracy",
)
BOOLEAN_FIELDS = {
    "ground_accuracy": "ground_correct",
    "ground_top5_accuracy": "ground_top5_correct",
    "decision_accuracy": "decision_correct",
    "joint_accuracy": "joint_correct",
}
T95_DF2 = 4.302652729911275


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_result(root: Path, name: str) -> dict[str, Any]:
    path = root / name / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("status") != "passed":
        raise RuntimeError(f"Experiment did not pass: {name}")
    if result.get("metric_scope") != "offline_heldout_ovon_grounding_and_decision_subset":
        raise RuntimeError(f"Unexpected metric scope: {name}")
    if result.get("sr_spl_claim_allowed") is not False:
        raise RuntimeError(f"SR/SPL claim guard missing: {name}")
    result["_name"] = name
    result["_path"] = str(path)
    result["_sha256"] = sha256_file(path)
    return result


def sample_identity(result: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            record["scene_id"],
            record["sample_index"],
            record["episode_id"],
            record["sub_episode_id"],
            record["time_step"],
            record["is_object_decision"],
        )
        for record in result["best_validation"]["records"]
    ]


def describe(values: list[float]) -> dict[str, float | int]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    half_width = T95_DF2 * std / math.sqrt(3) if len(values) == 3 else 0.0
    return {
        "n_seeds": len(values),
        "mean": mean,
        "sample_std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def exact_mcnemar_p(wins: int, losses: int) -> float:
    discordant = wins + losses
    if discordant == 0:
        return 1.0
    tail = sum(
        math.comb(discordant, index)
        for index in range(min(wins, losses) + 1)
    ) / (2**discordant)
    return min(1.0, 2.0 * tail)


def paired_binary(result: dict[str, Any], field: str) -> dict[str, int | float]:
    wins = 0
    losses = 0
    ties = 0
    for record in result["best_validation"]["records"]:
        baseline = bool(record["baseline"][field])
        fused = bool(record["fused"][field])
        if fused and not baseline:
            wins += 1
        elif baseline and not fused:
            losses += 1
        else:
            ties += 1
    return {
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "net_wins": wins - losses,
        "exact_mcnemar_p_two_sided": exact_mcnemar_p(wins, losses),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("runtime/ptv3/optimized_v3_trials"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/ptv3/status/optimized_v7_formal_summary.json"),
    )
    args = parser.parse_args()

    full = [read_result(args.experiment_root, name) for name in FULL_TRIALS]
    ablations = [read_result(args.experiment_root, name) for name in ABLATION_TRIALS]
    reference_identity = sample_identity(full[0])
    reference_manifest = full[0]["alignment_manifest"]["sha256"]
    reference_implementation = full[0].get("implementation")
    reference_architecture = full[0]["spatial_residual_audit"]["architecture"]
    for result in [*full[1:], *ablations]:
        if sample_identity(result) != reference_identity:
            raise RuntimeError(f"Validation sample identity drifted: {result['_name']}")
        if result["alignment_manifest"]["sha256"] != reference_manifest:
            raise RuntimeError(f"Alignment manifest drifted: {result['_name']}")
        if result.get("implementation") != reference_implementation:
            raise RuntimeError(f"Implementation source drifted: {result['_name']}")
        if result["spatial_residual_audit"]["architecture"] != reference_architecture:
            raise RuntimeError(f"Spatial architecture drifted: {result['_name']}")

    aggregate: dict[str, Any] = {}
    for branch in ("baseline", "fused"):
        aggregate[branch] = {
            metric: describe(
                [
                    float(result["best_validation"]["aggregate"][branch][metric])
                    for result in full
                ]
            )
            for metric in METRICS
        }
    aggregate["fused_minus_baseline"] = {
        metric: describe(
            [
                float(result["best_validation"]["aggregate"]["fused"][metric])
                - float(result["best_validation"]["aggregate"]["baseline"][metric])
                for result in full
            ]
        )
        for metric in METRICS
    }

    payload = {
        "schema": "nav3r-ptv3-optimized-v7-formal-summary/v1",
        "status": "complete",
        "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
        "selection_note": (
            "The fixed five-scene held-out panel was also used for adapter/checkpoint "
            "selection, so this is validation evidence rather than a blind test set."
        ),
        "train_scene_count": len(full[0]["train_scenes"]),
        "validation_scene_count": len(full[0]["validation_scenes"]),
        "validation_decision_count": full[0]["validation_decision_count"],
        "alignment_manifest_sha256": reference_manifest,
        "implementation": reference_implementation,
        "spatial_architecture": reference_architecture,
        "full_multiseed": aggregate,
        "paired_seed_results": {
            str(result["seed"]): {
                metric: paired_binary(result, field)
                for metric, field in BOOLEAN_FIELDS.items()
            }
            for result in full
        },
        "ablations_seed42": {
            result["point_ablation"]: {
                "metrics": {
                    metric: float(
                        result["best_validation"]["aggregate"]["fused"][metric]
                    )
                    for metric in METRICS
                },
                "minus_full_seed42": {
                    metric: float(
                        result["best_validation"]["aggregate"]["fused"][metric]
                    )
                    - float(full[0]["best_validation"]["aggregate"]["fused"][metric])
                    for metric in METRICS
                },
            }
            for result in ablations
        },
        "experiments": [
            {
                "name": result["_name"],
                "seed": result["seed"],
                "point_ablation": result["point_ablation"],
                "best_step": result["best_step"],
                "result": result["_path"],
                "result_sha256": result["_sha256"],
            }
            for result in [*full, *ablations]
        ],
        "uncertainty_note": (
            "95% intervals use Student-t over three training seeds (df=2). "
            "Paired exact McNemar tests are reported per seed and are exploratory."
        ),
        "closed_loop_navigation_claim_allowed": False,
        "sr_spl_claim_allowed": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
