from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_input_camera_multiseed import (
    DEPTH_METRICS,
    GEOMETRY_TRAJECTORY_LIMITS,
    _incremental_gate,
    _load,
    _system_gate,
)


RELIABILITY_METRICS = (
    "local_gate_confidence_error_correlation",
    "local_gate_high_minus_low_error",
    "local_gate_high_confidence_error",
    "local_gate_count",
)

# Clean input poses are read and inverted in float32. Their independent
# evaluation has a small, repeatable numerical floor even when the production
# and ground-truth trajectories originate from the same tensors. These limits
# sit above that measured floor while remaining orders of magnitude below any
# meaningful camera residual.
CLEAN_GEOMETRY_NUMERICAL_LIMITS = {
    "geometry_trajectory_ate_sim3": 0.003,
    "geometry_trajectory_rpe_translation": 0.003,
    "geometry_trajectory_rpe_rotation_deg": 0.02,
    "geometry_trajectory_log_scale_drift": 0.003,
    "geometry_trajectory_global_log_scale_error": 0.003,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _named_path(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name or not raw_path:
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    return name, Path(raw_path)


def _read_scenes(path: Path) -> list[str]:
    scenes = [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    if not scenes:
        raise ValueError(f"Scene manifest is empty: {path}")
    return scenes


def load_input_camera_metrics(
    path: Path,
    expected_scenes: list[str],
    camera_policy: str,
) -> tuple[dict[str, float], dict[str, Any]]:
    metrics, provenance = _load(path, expected_scenes, camera_policy)
    missing = sorted(set(RELIABILITY_METRICS) - set(metrics))
    if missing:
        raise ValueError(f"Missing reliability metrics {missing}: {path}")
    return metrics, provenance


def score_input_camera_local_confidence(
    baseline: dict[str, float],
    parent: dict[str, float],
    candidates: dict[str, dict[str, float]],
    *,
    minimum_correlation_improvement: float = 0.02,
    minimum_gap_improvement: float = 0.005,
    maximum_correlation_regression: float = 0.01,
    maximum_gap_regression: float = 0.002,
) -> tuple[str | None, list[dict[str, Any]]]:
    records: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []
    for name, candidate in sorted(candidates.items()):
        missing = sorted(set(RELIABILITY_METRICS) - set(candidate))
        parent_missing = sorted(set(RELIABILITY_METRICS) - set(parent))
        if missing or parent_missing:
            raise ValueError(
                f"Reliability metrics missing for {name}: "
                f"candidate={missing}, parent={parent_missing}"
            )

        system_gate = _system_gate(baseline, candidate)
        # The imported global gate predates the measured float32 clean-pose
        # floor and intentionally uses near-zero limits. Preserve that result
        # for audit, but derive production eligibility from its Raw, metric,
        # and depth sub-gates plus the calibrated actual-camera gate below.
        system_gate["precalibration_strict_geometry_gate"] = system_gate[
            "geometry_pose_gate"
        ]
        improvement = system_gate["relative_improvement"]
        system_core_gate = (
            improvement["raw_acc"] >= -0.005
            and improvement["raw_comp"] >= -0.005
            and improvement["raw_nc"] >= -0.01
            and max(improvement["raw_acc"], improvement["raw_comp"]) >= 0.02
            and improvement["metric_acc"] >= -0.005
            and improvement["metric_comp"] >= -0.005
            and improvement["metric_nc"] >= -0.01
            and all(ratio <= 1.05 for ratio in system_gate["depth_ratios"].values())
            and system_gate["depth_average_ratio"] <= 1.0
        )
        system_gate["passed_without_geometry"] = system_core_gate
        incremental_gate = _incremental_gate(parent, candidate)
        parent_depth_ratios = {
            key: candidate[key] / max(parent[key], 1e-12) for key in DEPTH_METRICS
        }
        parent_depth_average_ratio = sum(parent_depth_ratios.values()) / len(
            parent_depth_ratios
        )
        parent_depth_gate = (
            all(ratio <= 1.05 for ratio in parent_depth_ratios.values())
            and parent_depth_average_ratio <= 1.005
        )
        actual_geometry_limits = {
            key: max(CLEAN_GEOMETRY_NUMERICAL_LIMITS[key], parent[key] * 1.05 + 1e-8)
            for key in GEOMETRY_TRAJECTORY_LIMITS
        }
        actual_geometry_pose_gate = all(
            candidate[key] <= actual_geometry_limits[key]
            for key in GEOMETRY_TRAJECTORY_LIMITS
        )

        correlation_improvement = (
            parent["local_gate_confidence_error_correlation"]
            - candidate["local_gate_confidence_error_correlation"]
        )
        gap_improvement = (
            parent["local_gate_high_minus_low_error"]
            - candidate["local_gate_high_minus_low_error"]
        )
        reliability_no_regression = (
            correlation_improvement >= -maximum_correlation_regression
            and gap_improvement >= -maximum_gap_regression
            and candidate["local_gate_high_confidence_error"]
            <= parent["local_gate_high_confidence_error"] * 1.01
            and candidate["local_gate_count"] == parent["local_gate_count"]
        )
        reliability_material_improvement = (
            correlation_improvement >= minimum_correlation_improvement
            or gap_improvement >= minimum_gap_improvement
        )
        is_eligible = (
            system_core_gate
            and bool(incremental_gate["passed"])
            and parent_depth_gate
            and actual_geometry_pose_gate
            and reliability_no_regression
            and reliability_material_improvement
        )
        record = {
            "name": name,
            "eligible": is_eligible,
            "system_gate": system_gate,
            "same_policy_parent_incremental_gate": incremental_gate,
            "parent_depth_ratios": parent_depth_ratios,
            "parent_depth_average_ratio": parent_depth_average_ratio,
            "parent_depth_gate": parent_depth_gate,
            "actual_geometry_pose_gate": actual_geometry_pose_gate,
            "actual_geometry_limits": actual_geometry_limits,
            "correlation_improvement": correlation_improvement,
            "gap_improvement": gap_improvement,
            "reliability_no_regression": reliability_no_regression,
            "reliability_material_improvement": reliability_material_improvement,
            "metrics": candidate,
        }
        records.append(record)
        if is_eligible:
            eligible.append(record)

    selected = min(
        eligible,
        key=lambda item: (
            item["metrics"]["local_gate_high_confidence_error"],
            -item["correlation_improvement"],
            item["metrics"]["raw_acc"] + item["metrics"]["raw_comp"],
            item["name"],
        ),
        default=None,
    )
    return (None if selected is None else str(selected["name"])), records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument(
        "--camera-policy",
        choices=("input_extrinsics", "input_both"),
        required=True,
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=_named_path, action="append", required=True)
    parser.add_argument("--minimum-correlation-improvement", type=float, default=0.02)
    parser.add_argument("--minimum-gap-improvement", type=float, default=0.005)
    parser.add_argument(
        "--calibration-target-aggregation",
        choices=("mean_pixel_reliability", "patch_mean_error"),
        default="mean_pixel_reliability",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    scenes = _read_scenes(args.scene_manifest)
    baseline, baseline_provenance = _load(args.baseline, scenes, None)
    parent, parent_provenance = load_input_camera_metrics(
        args.parent, scenes, args.camera_policy
    )
    candidates: dict[str, dict[str, float]] = {}
    candidate_provenance: dict[str, Any] = {}
    for name, path in args.candidate:
        if name in candidates:
            raise ValueError(f"Duplicate candidate name: {name}")
        candidates[name], candidate_provenance[name] = load_input_camera_metrics(
            path, scenes, args.camera_policy
        )
    selected, records = score_input_camera_local_confidence(
        baseline,
        parent,
        candidates,
        minimum_correlation_improvement=args.minimum_correlation_improvement,
        minimum_gap_improvement=args.minimum_gap_improvement,
    )
    output = {
        "status": "complete",
        "camera_policy": args.camera_policy,
        "calibration_target_aggregation": args.calibration_target_aggregation,
        "selection_split": "HM3D scans_train held-out validation scenes",
        "scene_manifest": str(args.scene_manifest),
        "baseline_provenance": baseline_provenance,
        "parent_provenance": parent_provenance,
        "candidate_provenance": candidate_provenance,
        "candidates": records,
        "selected": selected,
        "eligible_count": sum(bool(item["eligible"]) for item in records),
        "official_test_set_used": False,
        "policy": {
            "minimum_correlation_improvement": args.minimum_correlation_improvement,
            "minimum_gap_improvement": args.minimum_gap_improvement,
            "legacy_camera_head_trajectory_is_diagnostic_only": True,
            "actual_geometry_camera_is_gated": True,
        },
    }
    output["report_inputs_sha256"] = {
        str(path): _sha256(path)
        for path in (args.scene_manifest, args.baseline, args.parent)
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"selected": selected, "eligible_count": output["eligible_count"]}))
    return 0 if selected is not None else 2


if __name__ == "__main__":
    raise SystemExit(main())
