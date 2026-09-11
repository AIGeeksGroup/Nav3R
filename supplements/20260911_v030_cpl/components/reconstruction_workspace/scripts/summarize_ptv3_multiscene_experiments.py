#!/usr/bin/env python3
"""Aggregate the frozen multi-scene PTv3/MTU3D offline experiments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


METRICS = (
    "mean_loss",
    "ground_accuracy",
    "ground_top5_accuracy",
    "decision_accuracy",
    "decision_balanced_accuracy",
    "decision_precision",
    "decision_recall",
    "decision_f1",
    "joint_accuracy",
)
FULL_NAMES = ("full_seed42", "full_seed123", "full_seed777")
ABLATION_NAMES = ("no_confidence_seed42", "shuffled_positions_seed42")
T95_DF2 = 4.302652729911275


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_result(root: Path, name: str) -> dict[str, Any]:
    path = root / name / "result.json"
    result = json.loads(path.read_text(encoding="utf-8"))
    if result.get("status") != "passed":
        raise RuntimeError(f"Experiment did not pass: {name}")
    result["_path"] = str(path)
    result["_sha256"] = sha256_file(path)
    return result


def sample_identity(result: dict[str, Any]) -> list[tuple[Any, ...]]:
    return [
        (
            record["scene_id"],
            record["episode_id"],
            record["sub_episode_id"],
            record["time_step"],
            record["is_object_decision"],
        )
        for record in result["best_validation"]["records"]
    ]


def summarize_values(values: list[float]) -> dict[str, float | int]:
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    half_width = T95_DF2 * std / math.sqrt(len(values)) if len(values) == 3 else 0.0
    return {
        "n_seeds": len(values),
        "mean": mean,
        "sample_std": std,
        "ci95_low": mean - half_width,
        "ci95_high": mean + half_width,
    }


def aggregate_multiseed(results: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for branch in ("baseline", "fused"):
        summary[branch] = {
            metric: summarize_values(
                [
                    float(result["best_validation"]["aggregate"][branch][metric])
                    for result in results
                ]
            )
            for metric in METRICS
        }
    summary["fused_minus_baseline"] = {
        metric: summarize_values(
            [
                float(result["best_validation"]["aggregate"]["fused"][metric])
                - float(result["best_validation"]["aggregate"]["baseline"][metric])
                for result in results
            ]
        )
        for metric in METRICS
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--experiment-root",
        type=Path,
        default=Path("runtime/ptv3/expanded_17x32_5x64"),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("runtime/ptv3/status/expanded_multiscene_summary.json"),
    )
    args = parser.parse_args()

    full = [read_result(args.experiment_root, name) for name in FULL_NAMES]
    ablations = {
        name: read_result(args.experiment_root, name) for name in ABLATION_NAMES
    }
    reference_identity = sample_identity(full[0])
    for result in [*full[1:], *ablations.values()]:
        if sample_identity(result) != reference_identity:
            raise RuntimeError("Validation sample identity differs across experiments")
    reference_manifest = full[0]["alignment_manifest"]["sha256"]
    if any(
        result["alignment_manifest"]["sha256"] != reference_manifest
        for result in [*full[1:], *ablations.values()]
    ):
        raise RuntimeError("Alignment manifest changed across experiments")

    seed42 = full[0]
    baseline42 = seed42["best_validation"]["aggregate"]["baseline"]
    ablation_summary = {}
    for name, result in ablations.items():
        baseline = result["best_validation"]["aggregate"]["baseline"]
        for metric in METRICS:
            if abs(float(baseline[metric]) - float(baseline42[metric])) > 1.0e-9:
                raise RuntimeError(f"Frozen baseline drifted in {name}:{metric}")
        fused = result["best_validation"]["aggregate"]["fused"]
        full_fused = seed42["best_validation"]["aggregate"]["fused"]
        ablation_summary[name] = {
            "metrics": {metric: float(fused[metric]) for metric in METRICS},
            "minus_full_seed42": {
                metric: float(fused[metric]) - float(full_fused[metric])
                for metric in METRICS
            },
        }

    payload = {
        "schema": "nav3r-ptv3-expanded-multiscene-summary/v1",
        "status": "complete",
        "metric_scope": "offline_heldout_ovon_not_closed_loop_navigation",
        "train_scene_count": len(full[0]["train_scenes"]),
        "validation_scene_count": len(full[0]["validation_scenes"]),
        "validation_decision_count": full[0]["validation_decision_count"],
        "alignment_manifest_sha256": reference_manifest,
        "full_multiseed": aggregate_multiseed(full),
        "ablations_seed42": ablation_summary,
        "experiments": [
            {
                "name": name,
                "seed": result["seed"],
                "point_ablation": result["point_ablation"],
                "best_step": result["best_step"],
                "result": result["_path"],
                "result_sha256": result["_sha256"],
            }
            for name, result in [
                *zip(FULL_NAMES, full),
                *ablations.items(),
            ]
        ],
        "uncertainty_note": (
            "95% confidence intervals use the two-sided Student-t interval "
            "over three training seeds (df=2); they quantify seed variation "
            "only, not closed-loop navigation uncertainty."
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
