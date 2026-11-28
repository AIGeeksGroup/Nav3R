from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts import (
    summarize_phase3ap_pose_uncertainty_mass_preserved as summary,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(payload), encoding="utf-8")


def _fixture(tmp_path: Path):
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    failure = tmp_path / "phase3an_failure.json"
    _write(failure, {"accepted": False})
    policy = {
        "status": (
            "predeclared_after_phase3an_failure_before_phase3ap_"
            "implementation_or_evaluation"
        ),
        "implementation_constraints": {
            "training": False,
            "checkpoint_search": False,
            "hyperparameter_sweep": False,
            "per_sequence_mass_constraint": True,
        },
        "parent_failure": {
            "report": str(failure),
            "report_sha256": _sha256(failure),
        },
        "stage_a": {
            "weights": str(weights),
            "weights_sha256": _sha256(weights),
        },
        "stage_a_acceptance": {
            "raw_accuracy_max_regression_fraction": 0.005,
            "raw_completeness_max_regression_fraction": 0.005,
            "metric_accuracy_max_regression_fraction": 0.005,
            "metric_completeness_max_regression_fraction": 0.005,
            "normal_metric_min_retention_fraction": 0.99,
            "individual_depth_metric_max_regression_fraction": 0.05,
            "depth_average_candidate_over_parent_max": 1.0,
            "minimum_correlation_improvement": 0.02,
            "minimum_gap_improvement": 0.005,
            "local_gate_mass_relative_error_max": 1e-6,
        },
        "official_test_set_used": False,
        "navigation_allowed": False,
    }
    policy_path = tmp_path / "policy.json"
    _write(policy_path, policy)

    common_config = {
        "data_root": "data",
        "split": "train",
        "scene_list_file": "val.txt",
        "kf_every": 1,
        "max_views": 8,
        "prior_source": "mvsplat",
        "mvsplat_near": 0.5,
        "mvsplat_far": 20.0,
        "point_outlier_quantile": 0.99,
        "mvsplat_adaptive_depth": False,
        "geometry_camera_policy": "input_both",
        "in_chans": 6,
        "hint_confidence_mode": "mask_confidence",
        "local_hint_fusion": True,
        "local_hint_hidden_dim": 64,
        "weights": str(weights),
        "pose_residual_bank": "bank.json",
        "pose_residual_scale": 0.1,
        "pose_residual_sampling": "trajectory",
        "pose_noise_probability": 1.0,
        "pose_noise_seed": 20260721,
    }
    parent_mean = {
        "raw_acc": 1.0,
        "raw_comp": 1.0,
        "metric_acc": 1.0,
        "metric_comp": 1.0,
        "raw_nc": 0.7,
        "metric_nc": 0.7,
        "depth_scale_consistency": 1.0,
        "depth_global_log_scale_error": 1.0,
        "geometry_trajectory_ate_sim3": 1.0,
        "geometry_trajectory_rpe_translation": 1.0,
        "geometry_trajectory_rpe_rotation_deg": 1.0,
        "geometry_trajectory_log_scale_drift": 1.0,
        "geometry_trajectory_global_log_scale_error": 1.0,
        "local_gate_confidence_error_correlation": 0.1,
        "local_gate_high_minus_low_error": 0.1,
    }
    candidate_mean = {
        **parent_mean,
        "raw_acc": 0.99,
        "raw_comp": 0.99,
        "metric_acc": 0.99,
        "metric_comp": 0.99,
        "raw_nc": 0.71,
        "metric_nc": 0.71,
        "depth_scale_consistency": 0.99,
        "depth_global_log_scale_error": 0.99,
        "local_gate_confidence_error_correlation": -0.1,
        "local_gate_high_minus_low_error": -0.2,
        "pose_hint_reliability_mean": 0.5,
        "pose_hint_reliability_min": 0.2,
        "pose_hint_reliability_max": 1.0,
        "pose_hint_gate_mass_relative_error": 1e-7,
    }
    paths = {}
    for role, mean in (("parent", parent_mean), ("candidate", candidate_mean)):
        directory = tmp_path / role
        directory.mkdir()
        metrics = directory / "metrics.json"
        _write(metrics, {"mean": mean})
        config = {
            **common_config,
            "pose_uncertainty_local_fusion": role == "candidate",
            "pose_uncertainty_mass_preserving": role == "candidate",
            "pose_uncertainty_translation_reference": 0.626469722201914,
            "pose_uncertainty_rotation_reference_deg": 16.9579819781286,
            "pose_uncertainty_min_scale": 0.2,
        }
        _write(directory / "run_config.json", config)
        paths[role] = metrics
    return policy_path, failure, paths


def _run(monkeypatch, tmp_path: Path, policy, failure, paths):
    output = tmp_path / "output.json"
    monkeypatch.setattr(
        "sys.argv",
        [
            "summary",
            "--parent",
            str(paths["parent"]),
            "--candidate",
            str(paths["candidate"]),
            "--policy",
            str(policy),
            "--failure-report",
            str(failure),
            "--output",
            str(output),
        ],
    )
    status = summary.main()
    return status, json.loads(output.read_text(encoding="utf-8"))


def test_phase3ap_accepts_mass_preserved_structural_fix(
    monkeypatch, tmp_path: Path
) -> None:
    policy, failure, paths = _fixture(tmp_path)
    status, output = _run(
        monkeypatch, tmp_path, policy, failure, paths
    )
    assert status == 0
    assert output["accepted"] is True
    assert output["depth_gates"]["average"] is True
    assert output["mass_gate"] is True


def test_phase3ap_rejects_depth_average_regression(
    monkeypatch, tmp_path: Path
) -> None:
    policy, failure, paths = _fixture(tmp_path)
    payload = json.loads(paths["candidate"].read_text(encoding="utf-8"))
    payload["mean"]["depth_scale_consistency"] = 1.01
    payload["mean"]["depth_global_log_scale_error"] = 1.01
    _write(paths["candidate"], payload)
    status, output = _run(
        monkeypatch, tmp_path, policy, failure, paths
    )
    assert status == 2
    assert output["accepted"] is False
    assert output["depth_gates"]["average"] is False


def test_phase3ap_rejects_unproven_mass_constraint(
    monkeypatch, tmp_path: Path
) -> None:
    policy, failure, paths = _fixture(tmp_path)
    payload = json.loads(paths["candidate"].read_text(encoding="utf-8"))
    payload["mean"]["pose_hint_gate_mass_relative_error"] = 1.1e-6
    _write(paths["candidate"], payload)
    status, output = _run(
        monkeypatch, tmp_path, policy, failure, paths
    )
    assert status == 2
    assert output["accepted"] is False
    assert output["mass_gate"] is False
