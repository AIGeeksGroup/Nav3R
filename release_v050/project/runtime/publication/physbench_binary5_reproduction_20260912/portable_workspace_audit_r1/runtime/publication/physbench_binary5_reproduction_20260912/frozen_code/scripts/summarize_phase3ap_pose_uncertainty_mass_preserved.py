from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


DISTANCE_METRICS = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
NORMAL_METRICS = ("raw_nc", "metric_nc")
DEPTH_METRICS = ("depth_scale_consistency", "depth_global_log_scale_error")
GEOMETRY_METRICS = (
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


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean(path: Path) -> dict[str, float]:
    payload = _load(path)
    mean = payload.get("mean")
    if not isinstance(mean, dict):
        raise ValueError(f"Missing mean metrics: {path}")
    return {key: float(value) for key, value in mean.items()}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--failure-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    policy = _load(args.policy)
    failure = _load(args.failure_report)
    if (
        policy.get("status")
        != "predeclared_after_phase3an_failure_before_phase3ap_implementation_or_evaluation"
        or policy.get("official_test_set_used") is not False
        or policy.get("navigation_allowed") is not False
        or policy["implementation_constraints"].get("training") is not False
        or policy["implementation_constraints"].get("checkpoint_search")
        is not False
        or policy["implementation_constraints"].get("hyperparameter_sweep")
        is not False
        or policy["implementation_constraints"].get(
            "per_sequence_mass_constraint"
        )
        is not True
    ):
        raise ValueError("Phase3ap policy is incomplete or changed")
    expected_failure = policy["parent_failure"]
    if (
        failure.get("accepted") is not False
        or _sha256(args.failure_report)
        != expected_failure["report_sha256"]
        or args.failure_report.resolve()
        != Path(expected_failure["report"]).resolve()
    ):
        raise ValueError("Phase3ap failure diagnosis provenance mismatch")

    parent = _mean(args.parent)
    candidate = _mean(args.candidate)
    parent_config_path = args.parent.with_name("run_config.json")
    candidate_config_path = args.candidate.with_name("run_config.json")
    parent_config = _load(parent_config_path)
    candidate_config = _load(candidate_config_path)

    pairing_mismatches: dict[str, dict[str, Any]] = {}
    for field in PAIRING_FIELDS:
        parent_value = parent_config.get(field)
        candidate_value = candidate_config.get(field)
        if field == "weights":
            matches = (
                Path(str(parent_value)).resolve()
                == Path(str(candidate_value)).resolve()
            )
        else:
            matches = parent_value == candidate_value
        if not matches:
            pairing_mismatches[field] = {
                "parent": parent_value,
                "candidate": candidate_value,
            }

    stage_a = policy["stage_a"]
    expected_candidate = {
        "pose_uncertainty_local_fusion": True,
        "pose_uncertainty_mass_preserving": True,
        "pose_uncertainty_translation_reference": 0.626469722201914,
        "pose_uncertainty_rotation_reference_deg": 16.9579819781286,
        "pose_uncertainty_min_scale": 0.2,
    }
    config_errors: dict[str, dict[str, Any]] = {}
    for field, expected in expected_candidate.items():
        actual = candidate_config.get(field)
        if actual != expected:
            config_errors[field] = {"actual": actual, "expected": expected}
    for field in (
        "pose_uncertainty_local_fusion",
        "pose_uncertainty_mass_preserving",
    ):
        if bool(parent_config.get(field, False)):
            config_errors[f"parent_{field}"] = {
                "actual": parent_config.get(field),
                "expected": False,
            }
    weights = Path(stage_a["weights"])
    if (
        not weights.is_file()
        or _sha256(weights) != stage_a["weights_sha256"]
        or Path(str(candidate_config.get("weights", ""))).resolve()
        != weights.resolve()
    ):
        config_errors["weights_provenance"] = {
            "actual": candidate_config.get("weights"),
            "expected": str(weights),
        }

    acceptance = policy["stage_a_acceptance"]
    distance_ratios = {
        key: candidate[key] / parent[key] for key in DISTANCE_METRICS
    }
    distance_thresholds = {
        "raw_acc": "raw_accuracy_max_regression_fraction",
        "raw_comp": "raw_completeness_max_regression_fraction",
        "metric_acc": "metric_accuracy_max_regression_fraction",
        "metric_comp": "metric_completeness_max_regression_fraction",
    }
    distance_gates = {
        key: ratio
        <= 1.0 + float(acceptance[distance_thresholds[key]])
        for key, ratio in distance_ratios.items()
    }
    normal_ratios = {
        key: candidate[key] / parent[key] for key in NORMAL_METRICS
    }
    normal_gates = {
        key: ratio
        >= float(acceptance["normal_metric_min_retention_fraction"])
        for key, ratio in normal_ratios.items()
    }
    depth_ratios = {
        key: candidate[key] / parent[key] for key in DEPTH_METRICS
    }
    depth_average_ratio = statistics.fmean(depth_ratios.values())
    depth_gates = {
        **{
            key: ratio
            <= 1.0
            + float(
                acceptance[
                    "individual_depth_metric_max_regression_fraction"
                ]
            )
            for key, ratio in depth_ratios.items()
        },
        "average": depth_average_ratio
        <= float(acceptance["depth_average_candidate_over_parent_max"]),
    }
    trajectory_differences = {
        key: abs(candidate[key] - parent[key]) for key in GEOMETRY_METRICS
    }
    trajectory_match = all(
        difference <= 1e-12
        for difference in trajectory_differences.values()
    )

    correlation_improvement = (
        parent["local_gate_confidence_error_correlation"]
        - candidate["local_gate_confidence_error_correlation"]
    )
    gap_improvement = (
        parent["local_gate_high_minus_low_error"]
        - candidate["local_gate_high_minus_low_error"]
    )
    reliability_gates = {
        "candidate_correlation_negative": (
            candidate["local_gate_confidence_error_correlation"] < 0
        ),
        "candidate_gap_negative": (
            candidate["local_gate_high_minus_low_error"] < 0
        ),
        "correlation_material": correlation_improvement
        >= float(acceptance["minimum_correlation_improvement"]),
        "gap_material": gap_improvement
        >= float(acceptance["minimum_gap_improvement"]),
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
    mass_relative_error = candidate[
        "pose_hint_gate_mass_relative_error"
    ]
    mass_gate = mass_relative_error <= float(
        acceptance["local_gate_mass_relative_error_max"]
    )

    accepted = (
        not pairing_mismatches
        and not config_errors
        and all(distance_gates.values())
        and all(normal_gates.values())
        and all(depth_gates.values())
        and trajectory_match
        and all(reliability_gates.values())
        and signal_active
        and mass_gate
    )
    report = {
        "status": "complete_candidate" if accepted else "complete_no_candidate",
        "accepted": accepted,
        "training": "none",
        "parent": parent,
        "candidate": candidate,
        "distance_ratios": distance_ratios,
        "distance_gates": distance_gates,
        "normal_ratios": normal_ratios,
        "normal_gates": normal_gates,
        "depth_ratios": depth_ratios,
        "depth_average_ratio": depth_average_ratio,
        "depth_gates": depth_gates,
        "trajectory_differences": trajectory_differences,
        "trajectory_match": trajectory_match,
        "correlation_improvement": correlation_improvement,
        "gap_improvement": gap_improvement,
        "reliability_gates": reliability_gates,
        "pose_reliability": pose_reliability,
        "pose_uncertainty_signal_active": signal_active,
        "pose_hint_gate_mass_relative_error": mass_relative_error,
        "mass_gate": mass_gate,
        "pairing_mismatches": pairing_mismatches,
        "config_errors": config_errors,
        "decision": (
            "Stage A passed; the predeclared no-training 3x3 replication may start."
            if accepted
            else "Stage A failed; stop without multiseed evaluation or parameter sweeps."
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
            "failure_report": {
                "path": str(args.failure_report.resolve()),
                "sha256": _sha256(args.failure_report),
            },
            "weights": {
                "path": str(weights.resolve()),
                "sha256": _sha256(weights),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "accepted": accepted,
                "depth_average_ratio": depth_average_ratio,
                "mass_relative_error": mass_relative_error,
                "correlation_improvement": correlation_improvement,
                "gap_improvement": gap_improvement,
            }
        )
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
