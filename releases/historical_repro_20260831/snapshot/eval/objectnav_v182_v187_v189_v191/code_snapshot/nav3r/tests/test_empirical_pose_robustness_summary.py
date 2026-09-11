import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.summarize_empirical_pose_robustness import (
    _validate_residual_bank_provenance,
    _validate_weights,
)


LOWER = (
    "raw_acc",
    "raw_comp",
    "metric_acc",
    "metric_comp",
    "trajectory_ate_sim3",
    "trajectory_rpe_translation",
    "trajectory_rpe_rotation_deg",
    "trajectory_log_scale_drift",
    "trajectory_global_log_scale_error",
    "depth_scale_consistency",
    "depth_global_log_scale_error",
)


def _write(
    path: Path,
    multiplier: float = 1.0,
    nc: float = 1.0,
    *,
    scale: float | None = None,
    seed: int | None = None,
    config_overrides: dict | None = None,
) -> None:
    values = {key: multiplier for key in LOWER}
    values.update(raw_nc=nc, metric_nc=nc)
    payload = {"mean": values}
    if (scale is None) != (seed is None):
        raise ValueError("scale and seed must be provided together")
    if scale is not None or config_overrides:
        config = {}
    if scale is not None and seed is not None:
        payload["scenes"] = [{"scene_id": "scene-a"}]
        config.update({
            "split": "train",
            "data_root": "data",
            "scene_list_file": "scenes.txt",
            "kf_every": 1,
            "max_views": 8,
            "prior_source": "mvsplat",
            "mvsplat_near": 0.5,
            "mvsplat_far": 20.0,
            "point_outlier_quantile": 0.99,
            "mvsplat_adaptive_depth": False,
            "pose_residual_scale": scale,
            "pose_noise_seed": seed,
            "pose_noise_probability": 1.0,
            "pose_residual_bank": "residuals.json",
        })
    if scale is not None or config_overrides:
        config.update(config_overrides or {})
        path.with_name("run_config.json").write_text(
            json.dumps(config),
            encoding="utf-8",
        )
    path.write_text(json.dumps(payload), encoding="utf-8")


def _weight_files(tmp_path: Path) -> tuple[Path, Path]:
    baseline = tmp_path / "baseline.safetensors"
    candidate = tmp_path / "candidate.safetensors"
    baseline.write_bytes(b"baseline")
    candidate.write_bytes(b"candidate")
    return baseline, candidate


def _weight_args(baseline: Path, candidate: Path) -> list[str]:
    return [
        "--baseline-weights",
        str(baseline),
        "--candidate-weights",
        str(candidate),
    ]


def _required_grid_args(scales: tuple[float, ...], seeds: tuple[int, ...]) -> list[str]:
    result = []
    for scale in scales:
        result.extend(["--required-scale", str(scale)])
    for seed in seeds:
        result.extend(["--required-seed", str(seed)])
    return result


def test_empirical_pose_summary_rejects_reused_wrong_weights(tmp_path: Path) -> None:
    expected = tmp_path / "expected.safetensors"
    wrong = tmp_path / "wrong.safetensors"
    expected.write_bytes(b"expected")
    wrong.write_bytes(b"wrong")

    with pytest.raises(ValueError, match="Weights provenance mismatch"):
        _validate_weights(
            {"weights": str(wrong)},
            metrics_path=tmp_path / "metrics.json",
            expected=expected,
        )


def test_empirical_pose_residual_bank_must_be_disjoint_from_evaluation(
    tmp_path: Path,
) -> None:
    weights = tmp_path / "baseline.safetensors"
    weights.write_bytes(b"baseline")
    source_manifest = tmp_path / "calibration.txt"
    source_manifest.write_text("scene-a\n", encoding="utf-8")
    bank = tmp_path / "residuals.json"
    bank.write_text(
        json.dumps(
            {
                "source_split": "train",
                "source_scene_list_file": str(source_manifest),
                "weights": str(weights),
                "scene_ids": ["scene-a"],
                "residual_count": 1,
                "residuals": [
                    {
                        "scene_id": "scene-a",
                        "translation": [0.0, 0.0, 0.0],
                        "rotation_axis_angle_deg": [0.0, 0.0, 0.0],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="overlap evaluation scenes"):
        _validate_residual_bank_provenance(
            bank,
            expected_evaluation_scenes=["scene-a"],
            expected_baseline_weights=weights,
        )


def test_empirical_pose_runner_requires_the_complete_scale_seed_grid() -> None:
    source = Path("scripts/run_phase3t_empirical_pose_robustness.sh").read_text(
        encoding="utf-8"
    )
    assert 'summary_args+=(--required-scale "${scale}")' in source
    assert 'summary_args+=(--required-seed "${seed}")' in source
    assert 'PHASE3T_SCALES:-0.1 0.25 1.0' in source
    assert 'PHASE3T_SEEDS:-20260721 20260722 20260723' in source


def test_empirical_pose_summary_requires_all_acceptance_seeds(tmp_path: Path) -> None:
    baseline_weights, candidate_weights = _weight_files(tmp_path)
    baseline_clean_dir = tmp_path / "baseline_clean"
    candidate_clean_dir = tmp_path / "candidate_clean"
    baseline_clean_dir.mkdir()
    candidate_clean_dir.mkdir()
    baseline_clean = baseline_clean_dir / "metrics.json"
    candidate_clean = candidate_clean_dir / "metrics.json"
    _write(baseline_clean, config_overrides={"weights": str(baseline_weights)})
    _write(candidate_clean, 0.98, 1.01, config_overrides={"weights": str(candidate_weights)})
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\n", encoding="utf-8")
    pairs = []
    for seed, candidate_multiplier in ((1, 0.99), (2, 1.01)):
        baseline_dir = tmp_path / f"baseline_{seed}"
        candidate_dir = tmp_path / f"candidate_{seed}"
        baseline_dir.mkdir()
        candidate_dir.mkdir()
        baseline = baseline_dir / "metrics.json"
        candidate = candidate_dir / "metrics.json"
        _write(baseline, scale=0.1, seed=seed, config_overrides={"weights": str(baseline_weights)})
        _write(candidate, candidate_multiplier, scale=0.1, seed=seed, config_overrides={"weights": str(candidate_weights)})
        pairs.extend(["--pair", f"0.1={seed}={baseline}={candidate}"])
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_empirical_pose_robustness.py",
            "--baseline-clean",
            str(baseline_clean),
            "--candidate-clean",
            str(candidate_clean),
            *_weight_args(baseline_weights, candidate_weights),
            "--scene-manifest",
            str(manifest),
            *_required_grid_args((0.1,), (1, 2, 3)),
            "--output",
            str(output),
            *pairs,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Seed set for scale 0.1 must be [1, 2, 3], got [1, 2]" in result.stderr
    assert not output.exists()


def test_empirical_pose_summary_rejects_duplicate_scale_seed_pair(tmp_path: Path) -> None:
    baseline_weights, candidate_weights = _weight_files(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\n", encoding="utf-8")
    paths = {}
    for name in ("baseline_clean", "candidate_clean", "baseline", "candidate"):
        result_dir = tmp_path / name
        result_dir.mkdir()
        paths[name] = result_dir / "metrics.json"
        weights = baseline_weights if name.startswith("baseline") else candidate_weights
        if name.endswith("clean"):
            _write(paths[name], config_overrides={"weights": str(weights)})
        else:
            _write(
                paths[name],
                scale=0.1,
                seed=1,
                config_overrides={"weights": str(weights)},
            )
    pair = f"0.1=1={paths['baseline']}={paths['candidate']}"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_empirical_pose_robustness.py",
            "--baseline-clean",
            str(paths["baseline_clean"]),
            "--candidate-clean",
            str(paths["candidate_clean"]),
            *_weight_args(baseline_weights, candidate_weights),
            "--scene-manifest",
            str(manifest),
            "--pair",
            pair,
            "--pair",
            pair,
            *_required_grid_args((0.1,), (1, 2, 3)),
            "--output",
            str(tmp_path / "summary.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "Every scale/seed pair must be unique" in result.stderr


def test_empirical_pose_summary_reports_stress_without_gating_it(tmp_path: Path) -> None:
    baseline_weights, candidate_weights = _weight_files(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\n", encoding="utf-8")
    paths = {}
    for name, multiplier in (("baseline_clean", 1.0), ("candidate_clean", 0.98)):
        result_dir = tmp_path / name
        result_dir.mkdir()
        paths[name] = result_dir / "metrics.json"
        weights = baseline_weights if name.startswith("baseline") else candidate_weights
        _write(paths[name], multiplier, config_overrides={"weights": str(weights)})
    pairs = []
    for scale, baseline_multiplier, candidate_multiplier in (
        (0.1, 1.0, 0.99),
        (1.0, 2.0, 3.0),
    ):
        for seed in (1, 2, 3):
            baseline_dir = tmp_path / f"baseline_{scale}_{seed}"
            candidate_dir = tmp_path / f"candidate_{scale}_{seed}"
            baseline_dir.mkdir()
            candidate_dir.mkdir()
            baseline = baseline_dir / "metrics.json"
            candidate = candidate_dir / "metrics.json"
            _write(
                baseline,
                baseline_multiplier,
                scale=scale,
                seed=seed,
                config_overrides={"weights": str(baseline_weights)},
            )
            _write(
                candidate,
                candidate_multiplier,
                scale=scale,
                seed=seed,
                config_overrides={"weights": str(candidate_weights)},
            )
            pairs.extend(["--pair", f"{scale}={seed}={baseline}={candidate}"])
    output = tmp_path / "summary.json"
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_empirical_pose_robustness.py",
            "--baseline-clean",
            str(paths["baseline_clean"]),
            "--candidate-clean",
            str(paths["candidate_clean"]),
            *_weight_args(baseline_weights, candidate_weights),
            "--scene-manifest",
            str(manifest),
            *_required_grid_args((0.1, 1.0), (1, 2, 3)),
            *pairs,
            "--output",
            str(output),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    payload = json.loads(output.read_text(encoding="utf-8"))
    assert payload["accepted"]
    assert not payload["scales"]["1.0"]["all_pairs_pass"]
    assert payload["policy"]["required_scales"] == [0.1, 1.0]
    assert payload["policy"]["required_seeds_per_scale"] == [1, 2, 3]


def test_empirical_pose_summary_rejects_unpaired_noise_config(tmp_path: Path) -> None:
    baseline_weights, candidate_weights = _weight_files(tmp_path)
    manifest = tmp_path / "scenes.txt"
    manifest.write_text("scene-a\n", encoding="utf-8")
    baseline_clean_dir = tmp_path / "baseline_clean"
    candidate_clean_dir = tmp_path / "candidate_clean"
    baseline_clean_dir.mkdir()
    candidate_clean_dir.mkdir()
    baseline_clean = baseline_clean_dir / "metrics.json"
    candidate_clean = candidate_clean_dir / "metrics.json"
    _write(baseline_clean, config_overrides={"weights": str(baseline_weights)})
    _write(candidate_clean, config_overrides={"weights": str(candidate_weights)})
    pairs = []
    for seed in (1, 2, 3):
        baseline_dir = tmp_path / f"baseline_{seed}"
        candidate_dir = tmp_path / f"candidate_{seed}"
        baseline_dir.mkdir()
        candidate_dir.mkdir()
        baseline = baseline_dir / "metrics.json"
        candidate = candidate_dir / "metrics.json"
        _write(baseline, scale=0.1, seed=seed, config_overrides={"weights": str(baseline_weights)})
        candidate_overrides = {"weights": str(candidate_weights)}
        if seed == 1:
            candidate_overrides["pose_residual_bank"] = "different.json"
        _write(candidate, scale=0.1, seed=seed, config_overrides=candidate_overrides)
        pairs.extend(["--pair", f"0.1={seed}={baseline}={candidate}"])
    result = subprocess.run(
        [
            sys.executable,
            "scripts/summarize_empirical_pose_robustness.py",
            "--baseline-clean",
            str(baseline_clean),
            "--candidate-clean",
            str(candidate_clean),
            *_weight_args(baseline_weights, candidate_weights),
            "--scene-manifest",
            str(manifest),
            *_required_grid_args((0.1,), (1, 2, 3)),
            *pairs,
            "--output",
            str(tmp_path / "summary.json"),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "mismatch for pose_residual_bank" in result.stderr
