from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


DISTANCE_METRICS = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
TRAJECTORY_METRICS = (
    "geometry_trajectory_ate_sim3",
    "geometry_trajectory_rpe_translation",
    "geometry_trajectory_rpe_rotation_deg",
    "geometry_trajectory_log_scale_drift",
    "geometry_trajectory_global_log_scale_error",
)
PAIRING_FIELDS = (
    "data_root",
    "split",
    "scene_list_file",
    "kf_every",
    "max_views",
    "prior_source",
    "mvsplat_near",
    "mvsplat_far",
    "point_outlier_quantile",
    "mvsplat_adaptive_depth",
    "geometry_camera_policy",
    "in_chans",
    "hint_confidence_mode",
    "local_hint_fusion",
    "local_hint_hidden_dim",
    "weights",
    "pose_residual_bank",
    "pose_residual_scale",
    "pose_residual_sampling",
    "pose_noise_probability",
    "pose_noise_seed",
)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _load(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(payload: dict[str, Any], path: Path) -> dict[str, float]:
    mean = payload.get("mean")
    if not isinstance(mean, dict):
        raise ValueError(f"Missing mean metrics: {path}")
    return {key: float(value) for key, value in mean.items()}


def _config(metrics_path: Path) -> tuple[Path, dict[str, Any]]:
    path = metrics_path.with_name("run_config.json")
    return path, _load(path)


def main() -> int:
    args = _parse_args()
    parent_payload = _load(args.parent)
    candidate_payload = _load(args.candidate)
    policy = _load(args.policy)
    parent = _mean(parent_payload, args.parent)
    candidate = _mean(candidate_payload, args.candidate)
    parent_config_path, parent_config = _config(args.parent)
    candidate_config_path, candidate_config = _config(args.candidate)

    pairing_mismatches: dict[str, dict[str, Any]] = {}
    for field in PAIRING_FIELDS:
        parent_value = parent_config.get(field)
        candidate_value = candidate_config.get(field)
        if field == "weights":
            values_match = (
                Path(str(parent_value)).resolve()
                == Path(str(candidate_value)).resolve()
            )
        else:
            values_match = parent_value == candidate_value
        if not values_match:
            pairing_mismatches[field] = {
                "parent": parent_value,
                "candidate": candidate_value,
            }

    signal = policy["uncertainty_signal"]
    expected_candidate = {
        "pose_uncertainty_local_fusion": True,
        "pose_uncertainty_translation_reference": float(
            signal["translation_reference_m"]
        ),
        "pose_uncertainty_rotation_reference_deg": float(
            signal["rotation_reference_deg"]
        ),
        "pose_uncertainty_min_scale": 0.2,
    }
    config_errors: dict[str, dict[str, Any]] = {}
    for field, expected in expected_candidate.items():
        actual = candidate_config.get(field)
        if actual != expected:
            config_errors[field] = {"actual": actual, "expected": expected}
    if bool(parent_config.get("pose_uncertainty_local_fusion", False)):
        config_errors["parent_pose_uncertainty_local_fusion"] = {
            "actual": parent_config.get("pose_uncertainty_local_fusion"),
            "expected": False,
        }

    requirements = policy["stage_a_no_training_diagnostic"]["requirements"]
    distance_ratios = {
        key: candidate[key] / parent[key] for key in DISTANCE_METRICS
    }
    distance_requirement_keys = {
        "raw_acc": "raw_accuracy_max_regression_fraction",
        "raw_comp": "raw_completeness_max_regression_fraction",
        "metric_acc": "metric_accuracy_max_regression_fraction",
        "metric_comp": "metric_completeness_max_regression_fraction",
    }
    distance_gates = {
        key: distance_ratios[key]
        <= 1.0 + float(requirements[distance_requirement_keys[key]])
        for key in DISTANCE_METRICS
    }
    trajectory_differences = {
        key: abs(candidate[key] - parent[key]) for key in TRAJECTORY_METRICS
    }
    trajectory_match = all(value <= 1e-12 for value in trajectory_differences.values())

    parent_corr = parent["local_gate_confidence_error_correlation"]
    candidate_corr = candidate["local_gate_confidence_error_correlation"]
    parent_gap = parent["local_gate_high_minus_low_error"]
    candidate_gap = candidate["local_gate_high_minus_low_error"]
    correlation_improvement = parent_corr - candidate_corr
    gap_improvement = parent_gap - candidate_gap
    reliability_gates = {
        "candidate_correlation_negative": candidate_corr < 0,
        "candidate_gap_negative": candidate_gap < 0,
        "correlation_material": correlation_improvement
        >= float(requirements["minimum_correlation_improvement"]),
        "gap_material": gap_improvement
        >= float(requirements["minimum_gap_improvement"]),
    }

    pose_reliability = {
        key: candidate[key]
        for key in (
            "pose_hint_reliability_mean",
            "pose_hint_reliability_min",
            "pose_hint_reliability_max",
        )
    }
    signal_active = (
        0.2 <= pose_reliability["pose_hint_reliability_min"] < 1.0
        and 0.2 < pose_reliability["pose_hint_reliability_mean"] < 1.0
        and pose_reliability["pose_hint_reliability_max"] == 1.0
    )

    accepted = (
        not pairing_mismatches
        and not config_errors
        and all(distance_gates.values())
        and trajectory_match
        and all(reliability_gates.values())
        and signal_active
    )
    report = {
        "status": "complete_candidate" if accepted else "complete_no_candidate",
        "accepted": accepted,
        "training": "none",
        "parent": parent,
        "candidate": candidate,
        "distance_ratios": distance_ratios,
        "distance_gates": distance_gates,
        "trajectory_differences": trajectory_differences,
        "trajectory_match": trajectory_match,
        "correlation_improvement": correlation_improvement,
        "gap_improvement": gap_improvement,
        "reliability_gates": reliability_gates,
        "pose_reliability": pose_reliability,
        "pose_uncertainty_signal_active": signal_active,
        "pairing_mismatches": pairing_mismatches,
        "config_errors": config_errors,
        "decision": (
            "Stage A passed; the predeclared Stage B local-gate training may start."
            if accepted
            else "Stage A failed; stop without training or scalar/checkpoint sweeps."
        ),
        "official_test_set_used": False,
        "navigation_used": False,
        "artifacts": {
            "parent_metrics": {
                "path": str(args.parent.resolve()),
                "sha256": _sha256(args.parent),
            },
            "parent_config": {
                "path": str(parent_config_path.resolve()),
                "sha256": _sha256(parent_config_path),
            },
            "candidate_metrics": {
                "path": str(args.candidate.resolve()),
                "sha256": _sha256(args.candidate),
            },
            "candidate_config": {
                "path": str(candidate_config_path.resolve()),
                "sha256": _sha256(candidate_config_path),
            },
            "policy": {
                "path": str(args.policy.resolve()),
                "sha256": _sha256(args.policy),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
