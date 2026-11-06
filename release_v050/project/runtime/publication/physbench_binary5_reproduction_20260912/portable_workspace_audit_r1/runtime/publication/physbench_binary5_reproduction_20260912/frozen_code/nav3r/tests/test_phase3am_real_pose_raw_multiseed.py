from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _mean(multiplier: float) -> dict[str, float]:
    return {
        "raw_acc": multiplier,
        "raw_comp": multiplier,
        "metric_acc": multiplier,
        "metric_comp": multiplier,
        "raw_nc": 1.0,
        "metric_nc": 1.0,
        "geometry_trajectory_ate_sim3": 0.1,
        "geometry_trajectory_rpe_translation": 0.1,
        "geometry_trajectory_rpe_rotation_deg": 0.1,
        "geometry_trajectory_log_scale_drift": 0.1,
        "geometry_trajectory_global_log_scale_error": 0.1,
        "depth_scale_consistency": multiplier,
        "depth_global_log_scale_error": multiplier,
        "local_gate_confidence_error_correlation": 0.2,
        "local_gate_high_minus_low_error": 0.2,
        "local_gate_high_confidence_error": multiplier,
        "local_gate_count": 100.0,
    }


def _result(
    directory: Path,
    *,
    scenes: list[str],
    weights: Path,
    residual_bank: Path,
    noise_seed: int,
    multiplier: float,
    native_phase1: bool,
) -> Path:
    directory.mkdir(parents=True)
    metrics = directory / "metrics.json"
    mean = _mean(multiplier)
    if native_phase1:
        for key in (
            "local_gate_confidence_error_correlation",
            "local_gate_high_minus_low_error",
            "local_gate_high_confidence_error",
            "local_gate_count",
        ):
            mean.pop(key)
    metrics.write_text(
        json.dumps(
            {
                "scenes": [{"scene_id": scene} for scene in scenes],
                "mean": mean,
            }
        ),
        encoding="utf-8",
    )
    config = {
        "split": "train",
        "data_root": "data/processed_hm3d",
        "scene_list_file": "validation.txt",
        "kf_every": 1,
        "max_views": 8,
        "prior_source": "mvsplat",
        "mvsplat_near": 0.5,
        "mvsplat_far": 20.0,
        "point_outlier_quantile": 0.99,
        "mvsplat_adaptive_depth": False,
        "geometry_camera_policy": "input_both",
        "pose_residual_bank": str(residual_bank),
        "pose_residual_sampling": "trajectory",
        "pose_residual_scale": 0.1,
        "pose_noise_seed": noise_seed,
        "pose_noise_probability": 1.0,
        "in_chans": 5 if native_phase1 else 6,
        "hint_confidence_mode": "binary" if native_phase1 else "mask_confidence",
        "local_hint_fusion": not native_phase1,
        "local_hint_hidden_dim": 64,
        "weights": str(weights.resolve()),
    }
    (directory / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    return metrics


def _clean_result(
    directory: Path,
    *,
    scenes: list[str],
    scene_manifest: Path,
    weights: Path,
) -> Path:
    directory.mkdir(parents=True)
    metrics = directory / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "scenes": [{"scene_id": scene} for scene in scenes],
                "mean": _mean(0.99),
            }
        ),
        encoding="utf-8",
    )
    (directory / "run_config.json").write_text(
        json.dumps(
            {
                "split": "train",
                "scene_list_file": str(scene_manifest),
                "geometry_camera_policy": "input_both",
                "pose_residual_bank": None,
                "weights": str(weights.resolve()),
            }
        ),
        encoding="utf-8",
    )
    return metrics


def test_phase3am_accepts_complete_fixed_three_by_three_raw_grid(
    tmp_path: Path,
) -> None:
    scenes = ["validation-scene"]
    scene_manifest = tmp_path / "validation.txt"
    scene_manifest.write_text("\n".join(scenes) + "\n", encoding="utf-8")
    parent_weights = tmp_path / "parent.safetensors"
    parent_weights.write_bytes(b"parent")
    calibration_manifest = tmp_path / "calibration.txt"
    calibration_manifest.write_text("calibration-scene\n", encoding="utf-8")
    residual_bank = tmp_path / "residuals.json"
    residual_bank.write_text(
        json.dumps(
            {
                "source_split": "train",
                "source_scene_list_file": str(calibration_manifest),
                "weights": str(parent_weights.resolve()),
                "scene_ids": ["calibration-scene"],
                "residual_count": 1,
                "residuals": [
                    {
                        "scene_id": "calibration-scene",
                        "translation": [0.1, 0.0, 0.0],
                        "rotation_axis_angle_deg": [0.0, 1.0, 0.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    candidate_weights = {}
    clean_metrics = {}
    for seed in (42, 123, 777):
        path = tmp_path / f"candidate-{seed}.safetensors"
        path.write_bytes(f"candidate-{seed}".encode())
        candidate_weights[seed] = path
        clean_metrics[seed] = _clean_result(
            tmp_path / f"clean-{seed}",
            scenes=scenes,
            scene_manifest=scene_manifest,
            weights=path,
        )

    global_report = tmp_path / "phase3ah.json"
    global_report.write_text(
        json.dumps(
            {
                "all_seeds_eligible": True,
                "required_seeds": [42, 123, 777],
                "camera_policy": "input_both",
                "official_test_set_used": False,
                "aggregate_incremental_improvement_at_least_0_5_percent": True,
                "same_policy_phase1_provenance": {
                    "weights_path": str(parent_weights),
                    "weights_sha256": _sha(parent_weights),
                },
                "seed_artifact_provenance": {
                    str(seed): {
                        "metrics_path": str(clean_metrics[seed]),
                        "metrics_sha256": _sha(clean_metrics[seed]),
                        "run_config_path": str(
                            clean_metrics[seed].with_name("run_config.json")
                        ),
                        "run_config_sha256": _sha(
                            clean_metrics[seed].with_name("run_config.json")
                        ),
                        "weights_path": str(weights),
                        "weights_sha256": _sha(weights),
                    }
                    for seed, weights in candidate_weights.items()
                },
                "seeds": {
                    str(seed): {
                        "same_policy_incremental_gate": {"passed": True},
                        "system_gate": {"passed": True},
                    }
                    for seed in candidate_weights
                },
            }
        ),
        encoding="utf-8",
    )
    phase3ak = tmp_path / "phase3ak.json"
    phase3ak.write_text(
        json.dumps(
            {
                "accepted": False,
                "acceptance": {
                    "material_raw_gain": True,
                    "reliability_gate": False,
                },
                "official_test_set_used": False,
            }
        ),
        encoding="utf-8",
    )
    phase3al = tmp_path / "phase3al.json"
    phase3al.write_text(
        json.dumps(
            {
                "accepted": False,
                "early_stopped": True,
                "training_completed": True,
                "official_test_set_used": False,
            }
        ),
        encoding="utf-8",
    )
    policy = tmp_path / "policy.json"
    policy.write_text(
        json.dumps(
            {
                "status": "predeclared_before_evaluation",
                "acceptance": {
                    "maximum_pairwise_distance_metric_regression_fraction": 0.005,
                    "raw_accuracy_and_completeness_are_primary": True,
                    "local_gate_reliability_is_diagnostic_not_a_selection_gate": True,
                },
                "selection_policy": {
                    "no_training": True,
                    "no_checkpoint_search": True,
                    "no_hyperparameter_sweep": True,
                    "no_pose_scale_sweep": True,
                },
                "official_test_set_used": False,
                "navigation_allowed": False,
            }
        ),
        encoding="utf-8",
    )

    records: list[str] = []
    for noise_seed in (20260721, 20260722, 20260723):
        parent = _result(
            tmp_path / f"parent-{noise_seed}",
            scenes=scenes,
            weights=parent_weights,
            residual_bank=residual_bank,
            noise_seed=noise_seed,
            multiplier=1.0,
            native_phase1=True,
        )
        for training_seed in (42, 123, 777):
            candidate = _result(
                tmp_path / f"candidate-{training_seed}-{noise_seed}",
                scenes=scenes,
                weights=candidate_weights[training_seed],
                residual_bank=residual_bank,
                noise_seed=noise_seed,
                multiplier=0.99,
                native_phase1=False,
            )
            records.extend(
                [
                    "--record",
                    f"{training_seed}={noise_seed}={parent}={candidate}",
                ]
            )

    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_phase3am_real_pose_raw_multiseed.py",
            "--global-report",
            str(global_report),
            "--phase3ak-report",
            str(phase3ak),
            "--phase3al-report",
            str(phase3al),
            "--policy",
            str(policy),
            "--scene-manifest",
            str(scene_manifest),
            "--output",
            str(output),
            *records,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["accepted"] is True
    assert len(payload["records"]) == 9
    assert set(payload["per_training_seed"]) == {"42", "123", "777"}
    assert payload["overall_raw_improvements"]["raw_acc"] >= 0.005
    assert payload["overall_raw_improvements"]["raw_comp"] >= 0.005

    frozen = tmp_path / "frozen.json"
    freeze_result = subprocess.run(
        [
            sys.executable,
            "scripts/freeze_phase3am_reconstruction_candidate.py",
            "--label",
            "phase3am-test",
            "--weights",
            str(candidate_weights[42]),
            "--clean-metrics",
            str(clean_metrics[42]),
            "--global-report",
            str(global_report),
            "--real-pose-report",
            str(output),
            "--residual-bank",
            str(residual_bank),
            "--output",
            str(frozen),
        ],
        capture_output=True,
        text=True,
    )
    assert freeze_result.returncode == 0, freeze_result.stderr
    frozen_payload = json.loads(frozen.read_text(encoding="utf-8"))
    assert frozen_payload["status"] == "frozen_reconstruction_candidate"
    assert frozen_payload["freeze_schema"] == "phase3am_raw_multiseed"
    assert frozen_payload["gates"]["real_pose_all_nine_pairs_passed"] is True


def test_phase3am_runner_is_evaluation_only_and_fixed() -> None:
    source = Path("scripts/run_phase3am_real_pose_raw_multiseed.sh").read_text(
        encoding="utf-8"
    )
    assert "run_phase3_optimization" not in source
    assert "for training_seed in 123 777" in source
    assert "for noise_seed in 20260721 20260722 20260723" in source
    assert "--pose_residual_sampling trajectory" in source
    assert "--pose_residual_scale 0.1" in source
    assert "--geometry_camera_policy input_both" in source
    assert "phase3ai_phase3ah_seed42" in source
    assert "phase3ai_phase1_input_both" in source


def test_phase3am_freeze_runner_defers_official_test_until_freeze() -> None:
    source = Path("scripts/run_phase3am_freeze_and_final_test.sh").read_text(
        encoding="utf-8"
    )
    freeze_position = source.index(
        "scripts/freeze_phase3am_reconstruction_candidate.py"
    )
    final_position = source.index("scripts/run_frozen_reconstruction_final_test.sh")
    assert freeze_position < final_position
    assert "phase3am_real_pose_raw_multiseed.json" in source
    assert "hm3d_nav3r_v1_test.txt" not in source
    immutable = Path(
        "scripts/immutable/run_phase3am_freeze_and_final_test_0dee549d.sh"
    ).read_text(encoding="utf-8")
    assert "phase3am_freeze_final_core.sha256" in immutable
    assert "sha256sum --check --strict" in immutable
    assert (
        "0dee549df5a49439cafe4d53ec1735c59ec76d152eb6a0ca0654dd69d166e76f"
        in immutable
    )
