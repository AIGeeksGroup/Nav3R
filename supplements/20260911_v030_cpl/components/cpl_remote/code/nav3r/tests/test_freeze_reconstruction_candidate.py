import hashlib
import json
from pathlib import Path
import subprocess
import sys


METRICS = {
    "raw_acc": 1.0,
    "raw_comp": 1.0,
    "raw_nc": 1.0,
    "metric_acc": 1.0,
    "metric_comp": 1.0,
    "metric_nc": 1.0,
    "geometry_trajectory_ate_sim3": 1.0,
    "geometry_trajectory_rpe_translation": 1.0,
    "geometry_trajectory_rpe_rotation_deg": 1.0,
    "geometry_trajectory_log_scale_drift": 1.0,
    "geometry_trajectory_global_log_scale_error": 1.0,
    "depth_scale_consistency": 1.0,
    "depth_global_log_scale_error": 1.0,
    "local_gate_confidence_error_correlation": -0.5,
    "local_gate_high_minus_low_error": -0.5,
    "local_gate_high_confidence_error": 1.0,
    "local_gate_count": 100.0,
}


def _artifacts(tmp_path: Path, *, accepted: bool = True) -> tuple[Path, Path, Path, Path]:
    weights = tmp_path / "model.safetensors"
    weights.write_bytes(b"weights")
    result_dir = tmp_path / "eval" / "HM3D"
    result_dir.mkdir(parents=True)
    metrics = result_dir / "metrics.json"
    metrics.write_text(
        json.dumps({"mean": METRICS, "scenes": [{"scene_id": "eval-scene"}]}),
        encoding="utf-8",
    )
    metrics.with_name("run_config.json").write_text(
        json.dumps(
            {
                "split": "train",
                "weights": str(weights),
                "geometry_camera_policy": "input_both",
                "pose_residual_bank": None,
            }
        ),
        encoding="utf-8",
    )
    seed_metric_paths = {"42": str(metrics)}
    seed_artifact_provenance = {}
    seed_records = {}
    for seed in ("42", "123", "777"):
        if seed == "42":
            seed_weights = weights
            seed_metrics = metrics
            seed_config = metrics.with_name("run_config.json")
        else:
            seed_weights = tmp_path / f"model_seed{seed}.safetensors"
            seed_weights.write_bytes(f"weights-{seed}".encode())
            seed_dir = tmp_path / f"eval_seed{seed}" / "HM3D"
            seed_dir.mkdir(parents=True)
            seed_metrics = seed_dir / "metrics.json"
            seed_metrics.write_text(
                json.dumps({"mean": METRICS, "scenes": [{"scene_id": "eval-scene"}]}),
                encoding="utf-8",
            )
            seed_config = seed_metrics.with_name("run_config.json")
            seed_config.write_text(
                json.dumps(
                    {
                        "split": "train",
                        "weights": str(seed_weights),
                        "geometry_camera_policy": "input_both",
                        "pose_residual_bank": None,
                    }
                ),
                encoding="utf-8",
            )
            seed_metric_paths[seed] = str(seed_metrics)
        seed_artifact_provenance[seed] = {
            "metrics_path": str(seed_metrics),
            "metrics_sha256": hashlib.sha256(seed_metrics.read_bytes()).hexdigest(),
            "run_config_path": str(seed_config),
            "run_config_sha256": hashlib.sha256(seed_config.read_bytes()).hexdigest(),
            "weights_path": str(seed_weights.resolve()),
            "weights_sha256": hashlib.sha256(seed_weights.read_bytes()).hexdigest(),
        }
        seed_records[seed] = {
            "eligible": accepted,
            "selection": {"metrics": METRICS},
        }
    multiseed = tmp_path / "multiseed.json"
    multiseed.write_text(
        json.dumps(
            {
                "all_seeds_eligible": accepted,
                "eligible_seed_count": 3 if accepted else 0,
                "official_test_set_used": False,
                "camera_policy": "input_both",
                "policy": {
                    "all_seeds_must_pass_geometry_and_reliability": True
                },
                "required_seeds": ["42", "123", "777"],
                "seed_metric_paths": seed_metric_paths,
                "seed_artifact_provenance": seed_artifact_provenance,
                "seeds": seed_records,
            }
        ),
        encoding="utf-8",
    )
    robustness = tmp_path / "robustness.json"
    baseline_weights = tmp_path / "baseline.safetensors"
    baseline_weights.write_bytes(b"baseline")
    calibration_manifest = tmp_path / "calibration-scenes.txt"
    calibration_manifest.write_text("calibration-scene\n", encoding="utf-8")
    residual_bank = tmp_path / "residuals.json"
    residual_bank.write_text(
        json.dumps(
            {
                "source_split": "train",
                "source_scene_list_file": str(calibration_manifest),
                "weights": str(baseline_weights),
                "scene_ids": ["calibration-scene"],
                "residual_count": 1,
                "residuals": [
                    {
                        "scene_id": "calibration-scene",
                        "translation": [0.0, 0.0, 0.0],
                        "rotation_axis_angle_deg": [0.0, 0.0, 0.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    robustness.write_text(
        json.dumps(
            {
                "accepted": accepted,
                "comparison_mode": "local_refinement",
                "official_test_set_used": False,
                "camera_policy": "input_both",
                "pose_residual_sampling": "trajectory",
                "policy": {
                    "all_acceptance_pairs_must_pass": True,
                    "required_scales": [0.1, 0.25, 1.0],
                    "required_noise_seeds_per_scale": [20260721, 20260722, 20260723],
                    "scale_noise_seed_pairs_must_be_unique": True,
                },
                "acceptance": {
                    "scale": 0.1,
                    "material_raw_gain": accepted,
                    "material_reliability_gain": accepted,
                    "reliability_gate": accepted,
                },
                "scales": {
                    str(scale): {
                        "records": [
                            {
                                "noise_seed": seed,
                                "passed_pair_gate": scale != 0.1 or accepted,
                            }
                            for seed in (20260721, 20260722, 20260723)
                        ]
                    }
                    for scale in (0.1, 0.25, 1.0)
                },
                "candidate_clean": METRICS,
                "artifacts": {
                    "residual_source_weights": {
                        "path": str(baseline_weights.resolve()),
                        "sha256": hashlib.sha256(baseline_weights.read_bytes()).hexdigest(),
                    },
                    "candidate_weights": {
                        "path": str(weights.resolve()),
                        "sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
                    },
                    "local_confidence_report": {
                        "path": str(multiseed.resolve()),
                        "sha256": hashlib.sha256(multiseed.read_bytes()).hexdigest(),
                    },
                },
                "residual_bank": {
                    "path": str(residual_bank),
                    "sha256": hashlib.sha256(residual_bank.read_bytes()).hexdigest(),
                    "source_split": "train",
                    "source_scene_manifest": str(calibration_manifest),
                    "source_scene_manifest_sha256": hashlib.sha256(
                        calibration_manifest.read_bytes()
                    ).hexdigest(),
                    "source_scene_count": 1,
                    "residual_count": 1,
                    "disjoint_from_evaluation_scenes": True,
                    "source_weights": str(baseline_weights.resolve()),
                },
            }
        ),
        encoding="utf-8",
    )
    return weights, metrics, multiseed, robustness


def _run(tmp_path: Path, *, accepted: bool) -> subprocess.CompletedProcess[str]:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=accepted)
    return subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "candidate",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )


def test_freeze_candidate_records_hashes_only_after_all_gates_pass(tmp_path: Path) -> None:
    result = _run(tmp_path, accepted=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads((tmp_path / "frozen.json").read_text(encoding="utf-8"))
    assert payload["status"] == "frozen_reconstruction_candidate"
    assert len(payload["sha256"]["weights"]) == 64
    assert payload["gates"]["official_test_set_used"] is False


def test_freeze_candidate_accepts_phase3ah_global_candidate_schema(tmp_path: Path) -> None:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=True)
    multiseed_payload = json.loads(multiseed.read_text(encoding="utf-8"))
    multiseed_payload.pop("policy")
    multiseed_payload.pop("seed_metric_paths")
    multiseed_payload["aggregate_incremental_improvement_at_least_0_5_percent"] = True
    multiseed_payload["seeds"] = {
        seed: {
            "same_policy_incremental_gate": {"passed": True},
            "system_gate": {"passed": True},
        }
        for seed in ("42", "123", "777")
    }
    multiseed.write_text(json.dumps(multiseed_payload), encoding="utf-8")

    robustness_payload = json.loads(robustness.read_text(encoding="utf-8"))
    robustness_payload["comparison_mode"] = "global_candidate"
    robustness_payload["acceptance"]["material_reliability_gain"] = None
    robustness_payload["acceptance"]["candidate_clean_absolute_reliability"] = True
    robustness_payload["artifacts"]["local_confidence_report"]["sha256"] = hashlib.sha256(
        multiseed.read_bytes()
    ).hexdigest()
    robustness.write_text(json.dumps(robustness_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "phase3ah_seed42",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen-global.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr


def test_freeze_candidate_rejects_failed_reports(tmp_path: Path) -> None:
    result = _run(tmp_path, accepted=False)
    assert result.returncode != 0
    assert not (tmp_path / "frozen.json").exists()


def test_freeze_candidate_rejects_clean_metrics_from_other_weights(tmp_path: Path) -> None:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=True)
    metrics.with_name("run_config.json").write_text(
        json.dumps({"split": "train", "weights": str(tmp_path / "other.safetensors")}),
        encoding="utf-8",
    )
    result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "candidate",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "provenance" in result.stderr or "do not belong" in result.stderr


def test_freeze_candidate_rejects_robustness_for_other_weights(tmp_path: Path) -> None:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=True)
    payload = json.loads(robustness.read_text(encoding="utf-8"))
    other = tmp_path / "other.safetensors"
    other.write_bytes(b"other")
    payload["artifacts"]["candidate_weights"] = {
        "path": str(other),
        "sha256": hashlib.sha256(other.read_bytes()).hexdigest(),
    }
    robustness.write_text(json.dumps(payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "candidate",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "different candidate weights" in result.stderr


def test_freeze_candidate_rejects_robustness_for_other_multiseed_report(
    tmp_path: Path,
) -> None:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=True)
    payload = json.loads(robustness.read_text(encoding="utf-8"))
    other = tmp_path / "other-multiseed.json"
    other.write_text("{}", encoding="utf-8")
    payload["artifacts"]["local_confidence_report"] = {
        "path": str(other.resolve()),
        "sha256": hashlib.sha256(other.read_bytes()).hexdigest(),
    }
    robustness.write_text(json.dumps(payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "candidate",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "different multi-seed report" in result.stderr


def test_freeze_candidate_rejects_incomplete_pose_robustness_grid(tmp_path: Path) -> None:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=True)
    payload = json.loads(robustness.read_text(encoding="utf-8"))
    payload["scales"]["0.25"]["records"].pop()
    robustness.write_text(json.dumps(payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "candidate",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "incomplete seed set" in result.stderr


def test_freeze_candidate_rechecks_residual_bank_scene_disjointness(
    tmp_path: Path,
) -> None:
    weights, metrics, multiseed, robustness = _artifacts(tmp_path, accepted=True)
    robust_payload = json.loads(robustness.read_text(encoding="utf-8"))
    bank_path = Path(robust_payload["residual_bank"]["path"])
    bank_payload = json.loads(bank_path.read_text(encoding="utf-8"))
    source_manifest = Path(bank_payload["source_scene_list_file"])
    source_manifest.write_text("eval-scene\n", encoding="utf-8")
    bank_payload["scene_ids"] = ["eval-scene"]
    bank_payload["residuals"][0]["scene_id"] = "eval-scene"
    bank_path.write_text(json.dumps(bank_payload), encoding="utf-8")
    robust_payload["residual_bank"]["sha256"] = hashlib.sha256(
        bank_path.read_bytes()
    ).hexdigest()
    robust_payload["residual_bank"]["source_scene_manifest_sha256"] = hashlib.sha256(
        source_manifest.read_bytes()
    ).hexdigest()
    robustness.write_text(json.dumps(robust_payload), encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_reconstruction_candidate.py",
            "--label",
            "candidate",
            "--weights",
            str(weights),
            "--clean-metrics",
            str(metrics),
            "--multiseed-report",
            str(multiseed),
            "--robustness-report",
            str(robustness),
            "--output",
            str(tmp_path / "frozen.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )

    assert result.returncode != 0
    assert "overlap clean validation scenes" in result.stderr
