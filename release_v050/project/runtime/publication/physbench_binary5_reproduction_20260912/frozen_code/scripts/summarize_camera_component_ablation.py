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
EXPECTED_SOURCES = {
    "predicted": "stream3r_predicted",
    "supplied_extrinsics": "supplied_extrinsics_diagnostic",
    "supplied_intrinsics": "supplied_intrinsics_diagnostic",
    "supplied_both": "supplied_diagnostic",
}


def _improvement(reference: float, changed: float, *, higher: bool) -> float:
    denominator = max(abs(reference), 1e-12)
    return (
        (changed - reference) / denominator
        if higher
        else (reference - changed) / denominator
    )


def _improvements(reference: dict[str, Any], changed: dict[str, Any]) -> dict[str, float]:
    result = {
        key: _improvement(float(reference[key]), float(changed[key]), higher=False)
        for key in LOWER_IS_BETTER
    }
    result.update(
        {
            key: _improvement(float(reference[key]), float(changed[key]), higher=True)
            for key in HIGHER_IS_BETTER
        }
    )
    return result


def _geometry_gate(improvement: dict[str, float]) -> bool:
    return (
        improvement["raw_acc"] >= -0.005
        and improvement["raw_comp"] >= -0.005
        and improvement["raw_nc"] >= -0.01
        and max(improvement["raw_acc"], improvement["raw_comp"]) >= 0.02
        and improvement["metric_acc"] >= -0.005
        and improvement["metric_comp"] >= -0.005
        and improvement["metric_nc"] >= -0.01
    )


def summarize(payloads: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if set(payloads) != set(EXPECTED_SOURCES):
        raise ValueError(f"Expected exactly {sorted(EXPECTED_SOURCES)}")
    scene_ids: list[str] | None = None
    for name, expected_source in EXPECTED_SOURCES.items():
        payload = payloads[name]
        if payload.get("geometry_pose_source") != expected_source:
            raise ValueError(f"Unexpected geometry source for {name}")
        current = [item["scene_id"] for item in payload.get("scenes", [])]
        if not current or (scene_ids is not None and current != scene_ids):
            raise ValueError("All four camera components must use the same ordered scenes")
        scene_ids = current

    reference = payloads["predicted"]["mean"]
    changes = {
        name: _improvements(reference, payloads[name]["mean"])
        for name in ("supplied_extrinsics", "supplied_intrinsics", "supplied_both")
    }
    invariant_differences: dict[str, dict[str, float]] = {}
    for name in ("supplied_extrinsics", "supplied_intrinsics", "supplied_both"):
        invariant_differences[name] = {
            key: abs(float(reference[key]) - float(payloads[name]["mean"][key]))
            for key in INVARIANT_MODEL_METRICS
        }
    max_invariant_difference = max(
        value
        for record in invariant_differences.values()
        for value in record.values()
    )
    if max_invariant_difference > 1e-9:
        raise ValueError(
            "Camera component ablation changed model/depth metrics: "
            f"{max_invariant_difference}"
        )

    both = changes["supplied_both"]
    pose = changes["supplied_extrinsics"]
    capture_ratio = {
        key: pose[key] / both[key] if both[key] > 0 else None
        for key in LOWER_IS_BETTER
    }
    finite_capture = [value for value in capture_ratio.values() if value is not None]
    extrinsics_explain_gain = (
        _geometry_gate(pose)
        and len(finite_capture) == len(LOWER_IS_BETTER)
        and min(finite_capture) >= 0.75
    )

    incremental_both_vs_pose = _improvements(
        payloads["supplied_extrinsics"]["mean"],
        payloads["supplied_both"]["mean"],
    )
    intrinsics_add_material_value = (
        incremental_both_vs_pose["raw_acc"] >= -0.005
        and incremental_both_vs_pose["raw_comp"] >= -0.005
        and incremental_both_vs_pose["raw_nc"] >= -0.01
        and incremental_both_vs_pose["metric_acc"] >= -0.005
        and incremental_both_vs_pose["metric_comp"] >= -0.005
        and incremental_both_vs_pose["metric_nc"] >= -0.01
        and (
            max(
                incremental_both_vs_pose["raw_acc"],
                incremental_both_vs_pose["raw_comp"],
            )
            >= 0.005
            or max(
                incremental_both_vs_pose["metric_acc"],
                incremental_both_vs_pose["metric_comp"],
            )
            >= 0.02
        )
    )
    gates = {name: _geometry_gate(record) for name, record in changes.items()}
    if gates["supplied_both"] and intrinsics_add_material_value:
        production_policy = "supplied_both"
    elif gates["supplied_extrinsics"]:
        production_policy = "supplied_extrinsics"
    elif gates["supplied_both"]:
        production_policy = "supplied_both"
    else:
        production_policy = None

    return {
        "status": "complete",
        "diagnostic": "camera_extrinsic_intrinsic_component_ablation",
        "scene_ids": scene_ids,
        "relative_improvement_vs_predicted": changes,
        "geometry_gate": gates,
        "extrinsics_capture_ratio_of_supplied_both": capture_ratio,
        "extrinsics_explain_at_least_75_percent_of_each_distance_gain": extrinsics_explain_gain,
        "supplied_intrinsics_incremental_improvement_vs_supplied_extrinsics": incremental_both_vs_pose,
        "supplied_intrinsics_add_material_value": intrinsics_add_material_value,
        "model_depth_metric_max_absolute_difference": max_invariant_difference,
        "selected_production_camera_policy": production_policy,
        "candidate_selection": False,
        "official_test_set_used": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in EXPECTED_SOURCES:
        parser.add_argument(f"--{name.replace('_', '-')}", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    paths = {
        name: getattr(args, name)
        for name in EXPECTED_SOURCES
    }
    report = summarize(
        {
            name: json.loads(path.read_text(encoding="utf-8"))
            for name, path in paths.items()
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
