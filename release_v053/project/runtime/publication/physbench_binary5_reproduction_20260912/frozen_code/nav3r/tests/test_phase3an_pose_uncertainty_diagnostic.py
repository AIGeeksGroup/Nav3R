from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
SUMMARY = ROOT / "scripts" / "summarize_phase3an_pose_uncertainty_diagnostic.py"
POLICY = ROOT / "reports" / "phase3an_pose_uncertainty_local_confidence_policy.json"


def _write_pair(tmp_path: Path, *, candidate_corr: float, candidate_gap: float) -> tuple[Path, Path]:
    parent_dir = tmp_path / "parent" / "HM3D"
    candidate_dir = tmp_path / "candidate" / "HM3D"
    parent_dir.mkdir(parents=True)
    candidate_dir.mkdir(parents=True)
    shared = {
        "data_root": "data/processed_hm3d",
        "split": "train",
        "scene_list_file": "configs/data_splits/hm3d_nav3r_v1_val.txt",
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
        "weights": str(POLICY.relative_to(ROOT)),
        "pose_residual_bank": "bank.json",
        "pose_residual_scale": 0.1,
        "pose_residual_sampling": "trajectory",
        "pose_noise_probability": 1.0,
        "pose_noise_seed": 20260721,
    }
    parent_config = {
        **shared,
        "weights": str(POLICY.resolve()),
        "pose_uncertainty_local_fusion": False,
    }
    candidate_config = {
        **shared,
        "pose_uncertainty_local_fusion": True,
        "pose_uncertainty_translation_reference": 0.626469722201914,
        "pose_uncertainty_rotation_reference_deg": 16.9579819781286,
        "pose_uncertainty_min_scale": 0.2,
    }
    trajectory = {
        "geometry_trajectory_ate_sim3": 0.4,
        "geometry_trajectory_rpe_translation": 0.3,
        "geometry_trajectory_rpe_rotation_deg": 8.0,
        "geometry_trajectory_log_scale_drift": 3.0,
        "geometry_trajectory_global_log_scale_error": 0.07,
    }
    parent_mean = {
        **trajectory,
        "raw_acc": 0.62,
        "raw_comp": 0.97,
        "metric_acc": 0.56,
        "metric_comp": 1.11,
        "local_gate_confidence_error_correlation": 0.11,
        "local_gate_high_minus_low_error": 0.10,
    }
    candidate_mean = {
        **trajectory,
        "raw_acc": 0.619,
        "raw_comp": 0.969,
        "metric_acc": 0.559,
        "metric_comp": 1.109,
        "local_gate_confidence_error_correlation": candidate_corr,
        "local_gate_high_minus_low_error": candidate_gap,
        "pose_hint_reliability_mean": 0.55,
        "pose_hint_reliability_min": 0.2,
        "pose_hint_reliability_max": 1.0,
    }
    for directory, config, mean in (
        (parent_dir, parent_config, parent_mean),
        (candidate_dir, candidate_config, candidate_mean),
    ):
        (directory / "run_config.json").write_text(
            json.dumps(config), encoding="utf-8"
        )
        (directory / "metrics.json").write_text(
            json.dumps({"mean": mean}), encoding="utf-8"
        )
    return parent_dir / "metrics.json", candidate_dir / "metrics.json"


def _run(tmp_path: Path, parent: Path, candidate: Path) -> tuple[subprocess.CompletedProcess[str], dict]:
    output = tmp_path / "report.json"
    result = subprocess.run(
        [
            sys.executable,
            str(SUMMARY),
            "--parent",
            str(parent),
            "--candidate",
            str(candidate),
            "--policy",
            str(POLICY),
            "--output",
            str(output),
        ],
        cwd=ROOT,
        text=True,
        capture_output=True,
        check=False,
    )
    return result, json.loads(output.read_text(encoding="utf-8"))


def test_phase3an_summary_accepts_only_material_absolute_reliability() -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        parent, candidate = _write_pair(
            tmp_path, candidate_corr=-0.03, candidate_gap=-0.02
        )
        result, report = _run(tmp_path, parent, candidate)

    assert result.returncode == 0
    assert report["accepted"] is True
    assert all(report["distance_gates"].values())
    assert report["trajectory_match"] is True


def test_phase3an_summary_rejects_positive_reliability_direction() -> None:
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as directory:
        tmp_path = Path(directory)
        parent, candidate = _write_pair(
            tmp_path, candidate_corr=0.05, candidate_gap=0.04
        )
        result, report = _run(tmp_path, parent, candidate)

    assert result.returncode == 2
    assert report["accepted"] is False
    assert report["reliability_gates"]["candidate_correlation_negative"] is False
