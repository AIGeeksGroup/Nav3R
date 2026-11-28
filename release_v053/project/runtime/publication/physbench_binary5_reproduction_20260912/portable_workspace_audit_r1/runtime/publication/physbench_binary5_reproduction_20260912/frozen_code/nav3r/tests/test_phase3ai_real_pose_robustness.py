from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.summarize_phase3ai_real_pose_robustness import (
    _metrics,
    _validate_pairing,
)

def _mean(
    multiplier: float,
    *,
    geometry: float = 0.1,
    absolute_reliable: bool = False,
) -> dict[str, float]:
    return {
        "raw_acc": 1.0 * multiplier,
        "raw_comp": 1.0,
        "metric_acc": 1.0 * multiplier,
        "metric_comp": 1.0,
        "raw_nc": 1.0,
        "metric_nc": 1.0,
        "geometry_trajectory_ate_sim3": geometry,
        "geometry_trajectory_rpe_translation": geometry,
        "geometry_trajectory_rpe_rotation_deg": geometry,
        "geometry_trajectory_log_scale_drift": geometry,
        "geometry_trajectory_global_log_scale_error": geometry,
        "depth_scale_consistency": 1.0 * multiplier,
        "depth_global_log_scale_error": 1.0 * multiplier,
        "local_gate_confidence_error_correlation": (
            -0.5 if absolute_reliable else (0.5 if multiplier == 1.0 else 0.45)
        ),
        "local_gate_high_minus_low_error": (
            -0.5 if absolute_reliable else (0.5 if multiplier == 1.0 else 0.49)
        ),
        "local_gate_high_confidence_error": 1.0 * multiplier,
        "local_gate_count": 100.0,
    }


def _write_result(
    directory: Path,
    *,
    scenes: list[str],
    weights: Path,
    residual_bank: Path | None,
    scale: float = 0.0,
    seed: int = 0,
    multiplier: float = 1.0,
    native_phase1: bool = False,
    absolute_reliable: bool = False,
) -> Path:
    directory.mkdir(parents=True)
    metrics = directory / "metrics.json"
    metrics.write_text(
        json.dumps(
            {
                "scenes": [{"scene_id": scene} for scene in scenes],
                "mean": _mean(multiplier, absolute_reliable=absolute_reliable),
            }
        ),
        encoding="utf-8",
    )
    config = {"split": "train", "weights": str(weights.resolve())}
    if residual_bank is not None:
        config.update(
            {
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
                "pose_residual_scale": scale,
                "pose_noise_seed": seed,
                "pose_noise_probability": 1.0,
                "in_chans": 5 if native_phase1 else 6,
                "hint_confidence_mode": "binary" if native_phase1 else "mask_confidence",
                "local_hint_fusion": not native_phase1,
                "local_hint_hidden_dim": 64,
            }
        )
    (directory / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    return metrics


@pytest.mark.parametrize("comparison_mode", ["local_refinement", "global_candidate"])
def test_phase3ai_accepts_complete_paired_trajectory_grid(
    tmp_path: Path, comparison_mode: str
) -> None:
    parent_weights = tmp_path / "parent.safetensors"
    candidate_weights = tmp_path / "candidate.safetensors"
    residual_weights = tmp_path / "residual_source.safetensors"
    local_report = tmp_path / "local-confidence.json"
    local_report.write_text("{}", encoding="utf-8")
    for path, value in (
        (parent_weights, b"parent"),
        (candidate_weights, b"candidate"),
        (residual_weights, b"residual-source"),
    ):
        path.write_bytes(value)

    validation = tmp_path / "validation.txt"
    calibration = tmp_path / "calibration.txt"
    validation.write_text("validation-scene\n", encoding="utf-8")
    calibration.write_text("calibration-scene\n", encoding="utf-8")
    residual_bank = tmp_path / "residuals.json"
    residual_bank.write_text(
        json.dumps(
            {
                "source_split": "train",
                "source_scene_list_file": str(calibration),
                "weights": str(residual_weights.resolve()),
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
    parent_clean = _write_result(
        tmp_path / "parent_clean",
        scenes=["validation-scene"],
        weights=parent_weights,
        residual_bank=None,
    )
    candidate_clean = _write_result(
        tmp_path / "candidate_clean",
        scenes=["validation-scene"],
        weights=candidate_weights,
        residual_bank=None,
        multiplier=0.99,
        absolute_reliable=comparison_mode == "global_candidate",
    )

    pairs: list[str] = []
    for seed in (1, 2, 3):
        parent = _write_result(
            tmp_path / f"parent_{seed}",
            scenes=["validation-scene"],
            weights=parent_weights,
            residual_bank=residual_bank,
            scale=0.1,
            seed=seed,
            native_phase1=comparison_mode == "global_candidate",
        )
        candidate = _write_result(
            tmp_path / f"candidate_{seed}",
            scenes=["validation-scene"],
            weights=candidate_weights,
            residual_bank=residual_bank,
            scale=0.1,
            seed=seed,
            multiplier=0.99,
            absolute_reliable=comparison_mode == "global_candidate",
        )
        pairs.extend(["--pair", f"0.1={seed}={parent}={candidate}"])

    output = tmp_path / "summary.json"
    command = [
        sys.executable,
        "scripts/summarize_phase3ai_real_pose_robustness.py",
        "--parent-clean",
        str(parent_clean),
        "--candidate-clean",
        str(candidate_clean),
        "--parent-weights",
        str(parent_weights),
        "--candidate-weights",
        str(candidate_weights),
        "--residual-source-weights",
        str(residual_weights),
        "--local-report",
        str(local_report),
        "--scene-manifest",
        str(validation),
        "--residual-bank",
        str(residual_bank),
        "--required-scale",
        "0.1",
        "--required-seed",
        "1",
        "--required-seed",
        "2",
        "--required-seed",
        "3",
        "--comparison-mode",
        comparison_mode,
        "--output",
        str(output),
        *pairs,
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["accepted"] is True
    assert payload["acceptance"]["material_raw_gain"] is True
    assert payload["pose_residual_sampling"] == "trajectory"
    assert payload["artifacts"]["local_confidence_report"]["path"] == str(
        local_report.resolve()
    )


def test_phase3ai_runner_uses_frozen_multiseed_result_and_paired_noise() -> None:
    source = Path("scripts/run_phase3ai_real_pose_robustness.sh").read_text(
        encoding="utf-8"
    )
    assert 'payload.get("all_seeds_eligible") is not True' in source
    assert "--pose_residual_sampling trajectory" in source
    assert "--geometry_camera_policy input_both" in source
    assert 'PHASE3AI_NOISE_SEEDS:-20260721 20260722 20260723' in source
    assert "PHASE3AI_LOCAL_REPORT" in source
    assert "PHASE3AI_LOGICAL_LABEL" in source
    assert "parent_artifact_provenance" in source
    assert "seed_artifact_provenance" in source
    assert "PHASE3AI_GLOBAL_ACTIVATION_REPORT" in source
    assert '{"step25", "step50", "step75", "step100"}' in source
    assert 'policy.get("navigation_allowed") is not False' in source


def test_phase3ak_runner_fixes_the_global_fallback_design() -> None:
    source = Path("scripts/run_phase3ak_phase3ah_real_pose_global.sh").read_text(
        encoding="utf-8"
    )
    assert 'PHASE3AI_COMPARISON_MODE="global_candidate"' in source
    assert 'PHASE3AI_LOCAL_REPORT="reports/phase3ah_step400_input_camera_multiseed.json"' in source
    assert 'PHASE3AI_GLOBAL_ACTIVATION_REPORT="reports/phase3aj_patch_mean_local_confidence_seed42_selection.json"' in source
    assert 'PHASE3AI_SCALES="0.1 0.25 1.0"' in source
    assert 'PHASE3AI_NOISE_SEEDS="20260721 20260722 20260723"' in source
    assert 'PHASE3AI_ACCEPTANCE_SCALE="0.1"' in source
    assert "run_phase3ai_real_pose_robustness_c6e9bb15.sh" in source


def test_phase3ak_rejection_summary_uses_all_acceptance_pairs_only() -> None:
    source = Path(
        "scripts/summarize_phase3ak_acceptance_scale_rejection.sh"
    ).read_text(encoding="utf-8")
    assert source.startswith("#!/usr/bin/env bash\nset -euo pipefail")
    assert source.count("--required-scale 0.1") == 1
    assert "--required-scale 0.25" not in source
    assert "--required-scale 1.0" not in source
    for seed in ("20260721", "20260722", "20260723"):
        assert f"--required-seed {seed}" in source
    assert "--comparison-mode global_candidate" in source
    assert 'if [[ "${summary_status}" -ne 2 ]]' in source


def test_phase3al_runner_changes_only_residual_sampling_and_uses_step100() -> None:
    source = Path(
        "scripts/run_phase3al_trajectory_local_confidence_seed42.sh"
    ).read_text(encoding="utf-8")
    assert "PHASE3_POSE_RESIDUAL_SAMPLING=trajectory" in source
    assert "PHASE3_LOCAL_GATE_TARGET_AGGREGATION=patch_mean_error" in source
    assert "PHASE3_LOCAL_GATE_CALIBRATION_WEIGHT=0.05" in source
    assert "PHASE3_LOCAL_GATE_RELIABILITY_SCALE=0.10" in source
    assert "PHASE3_LEARNING_RATE=1e-4" in source
    assert "PHASE3_FREEZE_MODE=local_hint_gate" in source
    assert "PHASE3_CHECKPOINT_INTERVAL=100" in source
    assert "Expected exactly one Phase3al step100 checkpoint" in source
    assert "step25" not in source and "step50" not in source and "step75" not in source
    for seed in ("20260721", "20260722", "20260723"):
        assert seed in source


def test_global_candidate_mode_allows_native_phase1_model_config(tmp_path: Path) -> None:
    metrics = tmp_path / "phase1.json"
    mean = _mean(1.0)
    for key in (
        "local_gate_confidence_error_correlation",
        "local_gate_high_minus_low_error",
        "local_gate_high_confidence_error",
        "local_gate_count",
    ):
        mean.pop(key)
    metrics.write_text(json.dumps({"mean": mean}), encoding="utf-8")
    loaded = _metrics(metrics, require_reliability=False)
    assert "raw_acc" in loaded
    with pytest.raises(ValueError, match="Missing metrics"):
        _metrics(metrics, require_reliability=True)

    shared = {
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
        "pose_residual_bank": "residuals.json",
        "pose_residual_sampling": "trajectory",
        "pose_residual_scale": 0.1,
        "pose_noise_seed": 1,
        "pose_noise_probability": 1.0,
    }
    parent = {
        **shared,
        "in_chans": 5,
        "hint_confidence_mode": "binary",
        "local_hint_fusion": False,
        "local_hint_hidden_dim": 64,
    }
    candidate = {
        **shared,
        "in_chans": 6,
        "hint_confidence_mode": "mask_confidence",
        "local_hint_fusion": True,
        "local_hint_hidden_dim": 64,
    }
    _validate_pairing(parent, candidate, comparison_mode="global_candidate")
    with pytest.raises(ValueError, match="parent config in_chans"):
        _validate_pairing(parent, candidate, comparison_mode="local_refinement")


def test_phase3al_accepts_fixed_horizon_trajectory_reliability_gain(
    tmp_path: Path,
) -> None:
    parent_weights = tmp_path / "parent.safetensors"
    candidate_weights = tmp_path / "candidate.safetensors"
    parent_weights.write_bytes(b"parent")
    candidate_weights.write_bytes(b"candidate")
    validation = tmp_path / "validation.txt"
    calibration = tmp_path / "calibration.txt"
    validation.write_text("validation-scene\n", encoding="utf-8")
    calibration.write_text("calibration-scene\n", encoding="utf-8")
    residual_bank = tmp_path / "residuals.json"
    residual_bank.write_text(
        json.dumps(
            {
                "source_split": "train",
                "source_scene_list_file": str(calibration),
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
    parent_clean = _write_result(
        tmp_path / "parent_clean",
        scenes=["validation-scene"],
        weights=parent_weights,
        residual_bank=None,
    )
    candidate_clean = _write_result(
        tmp_path / "candidate_clean",
        scenes=["validation-scene"],
        weights=candidate_weights,
        residual_bank=None,
        multiplier=0.999,
        absolute_reliable=True,
    )
    global_report = tmp_path / "phase3ah.json"
    global_report.write_text(
        json.dumps(
            {
                "all_seeds_eligible": True,
                "required_seeds": [42, 123, 777],
                "official_test_set_used": False,
                "camera_policy": "input_both",
                "aggregate_incremental_improvement_at_least_0_5_percent": True,
                "seed_artifact_provenance": {
                    "42": {
                        "weights_path": str(parent_weights.resolve()),
                        "weights_sha256": hashlib.sha256(
                            parent_weights.read_bytes()
                        ).hexdigest(),
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    pairs: list[str] = []
    for seed in (20260721, 20260722, 20260723):
        parent = _write_result(
            tmp_path / f"parent_{seed}",
            scenes=["validation-scene"],
            weights=parent_weights,
            residual_bank=residual_bank,
            scale=0.1,
            seed=seed,
        )
        candidate = _write_result(
            tmp_path / f"candidate_{seed}",
            scenes=["validation-scene"],
            weights=candidate_weights,
            residual_bank=residual_bank,
            scale=0.1,
            seed=seed,
            multiplier=0.999,
            absolute_reliable=True,
        )
        pairs.extend(["--pair", f"{seed}={parent}={candidate}"])

    output = tmp_path / "phase3al.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_phase3al_trajectory_local_confidence.py",
            "--parent-clean",
            str(parent_clean),
            "--candidate-clean",
            str(candidate_clean),
            "--parent-weights",
            str(parent_weights),
            "--candidate-weights",
            str(candidate_weights),
            "--global-report",
            str(global_report),
            "--scene-manifest",
            str(validation),
            "--output",
            str(output),
            *pairs,
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["accepted"] is True
    assert payload["training_pose_residual_sampling"] == "trajectory"
    assert payload["policy"]["checkpoint_selection"] is False
