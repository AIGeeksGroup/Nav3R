from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


LOWER_IS_BETTER = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
HIGHER_IS_BETTER = ("raw_nc", "metric_nc")
INVARIANT_MODEL_METRICS = (
    "trajectory_ate_sim3",
    "trajectory_rpe_translation",
    "trajectory_rpe_rotation_deg",
    "trajectory_log_scale_drift",
    "trajectory_global_log_scale_error",
    "depth_scale_consistency",
    "depth_global_log_scale_error",
)


def _relative_improvement(reference: float, changed: float, *, higher: bool) -> float:
    scale = max(abs(reference), 1e-12)
    return (changed - reference) / scale if higher else (reference - changed) / scale


def summarize(predicted: dict[str, Any], oracle: dict[str, Any]) -> dict[str, Any]:
    if predicted.get("geometry_pose_source") != "stream3r_predicted":
        raise ValueError("reference metrics are not predicted-pose geometry")
    if oracle.get("geometry_pose_source") != "supplied_diagnostic":
        raise ValueError("oracle metrics are not supplied-pose diagnostic geometry")
    predicted_scenes = [item["scene_id"] for item in predicted.get("scenes", [])]
    oracle_scenes = [item["scene_id"] for item in oracle.get("scenes", [])]
    if predicted_scenes != oracle_scenes or not predicted_scenes:
        raise ValueError("predicted and oracle scene order must match and be non-empty")

    first = predicted["mean"]
    second = oracle["mean"]
    improvements: dict[str, float] = {}
    for key in LOWER_IS_BETTER:
        improvements[key] = _relative_improvement(
            float(first[key]), float(second[key]), higher=False
        )
    for key in HIGHER_IS_BETTER:
        improvements[key] = _relative_improvement(
            float(first[key]), float(second[key]), higher=True
        )

    invariant_differences = {
        key: abs(float(first[key]) - float(second[key]))
        for key in INVARIANT_MODEL_METRICS
    }
    max_invariant_difference = max(invariant_differences.values(), default=0.0)
    if max_invariant_difference > 1e-9:
        raise ValueError(
            "pose-oracle run changed model/depth metrics: "
            f"max difference {max_invariant_difference}"
        )

    pose_is_dominant = (
        improvements["raw_acc"] > 0.0
        and improvements["raw_comp"] > 0.0
        and max(improvements["raw_acc"], improvements["raw_comp"]) >= 0.02
        and improvements["metric_acc"] > 0.0
        and improvements["metric_comp"] > 0.0
    )
    return {
        "status": "complete",
        "diagnostic": "supplied_pose_geometry_oracle",
        "scene_ids": predicted_scenes,
        "predicted_pose_metrics": {key: float(first[key]) for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER)},
        "supplied_pose_metrics": {key: float(second[key]) for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER)},
        "relative_improvement": improvements,
        "model_depth_metric_max_absolute_difference": max_invariant_difference,
        "pose_is_dominant_geometry_blocker": pose_is_dominant,
        "decision": (
            "Proceed to conservative supplied/predicted pose fusion, then evaluate with frozen real-pose residuals."
            if pose_is_dominant
            else "Do not pursue pose fusion; redesign depth/geometry supervision."
        ),
        "official_test_set_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predicted", type=Path, required=True)
    parser.add_argument("--oracle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = summarize(
        json.loads(args.predicted.read_text(encoding="utf-8")),
        json.loads(args.oracle.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
