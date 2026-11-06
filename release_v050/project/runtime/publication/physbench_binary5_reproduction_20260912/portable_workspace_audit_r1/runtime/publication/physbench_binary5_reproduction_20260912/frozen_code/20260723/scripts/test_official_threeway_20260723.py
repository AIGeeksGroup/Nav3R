from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.summarize_official_threeway_20260723 import summarize


ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _fixture(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    scenes = ["scene-a", "scene-b"]
    manifest = tmp_path / "test.txt"
    manifest.write_text("\n".join(scenes) + "\n", encoding="utf-8")
    mvsplat_ckpt = tmp_path / "mvsplat.ckpt"
    mvsplat_config = tmp_path / "mvsplat.yaml"
    mvsplat_ckpt.write_bytes(b"mvsplat")
    mvsplat_config.write_text("model: test\n", encoding="utf-8")

    roles = {
        "original_github_import": {
            "factor": 1.0,
            "in_chans": 5,
            "hint_confidence_mode": "binary",
            "local_hint_fusion": False,
        },
        "project_phase1_baseline": {
            "factor": 0.9,
            "in_chans": 5,
            "hint_confidence_mode": "binary",
            "local_hint_fusion": False,
        },
        "best_phase3am": {
            "factor": 0.8,
            "in_chans": 6,
            "hint_confidence_mode": "mask_confidence",
            "local_hint_fusion": True,
        },
    }
    paths: dict[str, Path] = {}
    policies: dict[str, dict[str, object]] = {}
    for index, (role, values) in enumerate(roles.items()):
        weights = tmp_path / f"{role}.safetensors"
        weights.write_bytes(role.encode("utf-8"))
        metrics_path = tmp_path / role / "HM3D" / "metrics.json"
        paths[role] = metrics_path
        factor = float(values["factor"])
        records = []
        for scene_index, scene in enumerate(scenes):
            base = 1.0 + scene_index * 0.1
            records.append(
                {
                    "scene_id": scene,
                    "raw_acc": base * factor,
                    "raw_comp": base * 2.0 * factor,
                    "metric_acc": base * 1.1 * factor,
                    "metric_comp": base * 2.1 * factor,
                    "depth_scale_consistency": base * 0.1 * factor,
                    "depth_global_log_scale_error": base * 0.2 * factor,
                    "raw_nc": 0.7 + index * 0.01,
                    "metric_nc": 0.71 + index * 0.01,
                    "peak_gpu_memory_mb": 1000.0 + index,
                }
            )
        means = {
            key: sum(float(record[key]) for record in records) / len(records)
            for key in (
                "raw_acc",
                "raw_comp",
                "metric_acc",
                "metric_comp",
                "depth_scale_consistency",
                "depth_global_log_scale_error",
                "raw_nc",
                "metric_nc",
            )
        }
        _write(
            metrics_path,
            {
                "scenes": records,
                "mean": means,
                "wall_clock_seconds": 10.0 + index,
                "total_views": 16,
                "views_per_second": 1.6,
            },
        )
        _write(
            metrics_path.with_name("run_config.json"),
            {
                "weights": str(weights),
                "data_root": str(tmp_path / "data"),
                "split": "test",
                "scene_list_file": str(manifest),
                "scene_ids": scenes,
                "kf_every": 1,
                "max_views": 8,
                "prior_source": "mvsplat",
                "mvsplat_ckpt": str(mvsplat_ckpt),
                "mvsplat_encoder_cfg": str(mvsplat_config),
                "mvsplat_near": 0.5,
                "mvsplat_far": 20.0,
                "mvsplat_adaptive_depth": False,
                "point_outlier_quantile": 0.99,
                "geometry_camera_policy": "input_both",
                "no_save_artifacts": True,
                "pose_noise_probability": 0.0,
                "pose_noise_translation_std": 0.0,
                "pose_noise_rotation_deg_std": 0.0,
                "pose_residual_bank": None,
                "in_chans": values["in_chans"],
                "hint_confidence_mode": values["hint_confidence_mode"],
                "local_hint_fusion": values["local_hint_fusion"],
            },
        )
        policies[role] = {
            "weights": str(weights),
            "weights_sha256": _sha(weights),
            "in_chans": values["in_chans"],
            "hint_confidence_mode": values["hint_confidence_mode"],
            "local_hint_fusion": values["local_hint_fusion"],
        }

    frozen = tmp_path / "frozen.json"
    frozen.write_text("{}\n", encoding="utf-8")
    policies["best_phase3am"]["frozen_manifest"] = str(frozen)
    policies["best_phase3am"]["frozen_manifest_sha256"] = _sha(frozen)
    policy = {
        "status": "predeclared_before_threeway_official_evaluation",
        "comparison_is_reporting_only": True,
        "model_selection_allowed": False,
        "training_or_tuning_after_results_allowed": False,
        **policies,
        "fixed_official_evaluation": {
            "data_root": str(tmp_path / "data"),
            "split": "test",
            "scene_manifest": str(manifest),
            "scene_manifest_sha256": _sha(manifest),
            "scene_count": 2,
            "kf_every": 1,
            "max_views": 8,
            "prior_source": "mvsplat",
            "mvsplat_checkpoint": str(mvsplat_ckpt),
            "mvsplat_checkpoint_sha256": _sha(mvsplat_ckpt),
            "mvsplat_encoder_config": str(mvsplat_config),
            "mvsplat_encoder_config_sha256": _sha(mvsplat_config),
            "mvsplat_near": 0.5,
            "mvsplat_far": 20.0,
            "mvsplat_adaptive_depth": False,
            "point_outlier_quantile": 0.99,
            "geometry_camera_policy": "input_both",
            "save_artifacts": False,
            "one_run_per_model": True,
            "no_checkpoint_search": True,
            "no_hyperparameter_sweep": True,
        },
        "navigation_allowed": False,
    }
    policy_path = tmp_path / "policy.json"
    _write(policy_path, policy)
    return policy_path, paths


def test_threeway_summary_uses_one_paired_official_protocol(
    tmp_path: Path,
) -> None:
    policy, paths = _fixture(tmp_path)
    report = summarize(
        policy_path=policy,
        original_metrics=paths["original_github_import"],
        baseline_metrics=paths["project_phase1_baseline"],
        best_metrics=paths["best_phase3am"],
    )
    assert report["status"] == "complete"
    assert report["all_pairing_fields_match"] is True
    assert report["scene_count"] == 2
    assert (
        report["pairwise"]["best_vs_original"][
            "improvement_percent_positive_is_better"
        ]["raw_acc"]
        == pytest.approx(20.0)
    )
    assert (
        report["pairwise"]["best_vs_phase1_baseline"][
            "improvement_percent_positive_is_better"
        ]["raw_comp"]
        == pytest.approx(11.1111111111)
    )
    assert report["rankings"]["raw_acc"][0]["model"] == "best_phase3am"
    assert report["rankings"]["raw_nc"][0]["model"] == "best_phase3am"


def test_threeway_summary_rejects_unpaired_config(tmp_path: Path) -> None:
    policy, paths = _fixture(tmp_path)
    config_path = paths["best_phase3am"].with_name("run_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["kf_every"] = 2
    _write(config_path, config)
    with pytest.raises(ValueError, match="common config mismatch"):
        summarize(
            policy_path=policy,
            original_metrics=paths["original_github_import"],
            baseline_metrics=paths["project_phase1_baseline"],
            best_metrics=paths["best_phase3am"],
        )


def test_threeway_summary_accepts_manifest_driven_scene_ids(
    tmp_path: Path,
) -> None:
    policy, paths = _fixture(tmp_path)
    for metrics_path in paths.values():
        config_path = metrics_path.with_name("run_config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["scene_ids"] = None
        _write(config_path, config)
    report = summarize(
        policy_path=policy,
        original_metrics=paths["original_github_import"],
        baseline_metrics=paths["project_phase1_baseline"],
        best_metrics=paths["best_phase3am"],
    )
    assert report["status"] == "complete"
    assert report["scene_count"] == 2


def test_threeway_runner_contains_all_models_and_no_tuning() -> None:
    source = (
        ROOT / "scripts" / "run_official_threeway_20260723.sh"
    ).read_text(encoding="utf-8")
    for label in (
        "original_github_import",
        "project_phase1_baseline",
        "best_phase3am",
    ):
        assert f"  {label} \\" in source
    assert "--split test" in source
    assert "--geometry_camera_policy input_both" in source
    assert "--no-mvsplat_adaptive_depth" in source
    assert "--pose_noise_probability 0.0" in source
    assert "--pose_noise_translation_std 0.0" in source
    assert "--pose_noise_rotation_deg_std 0.0" in source
    assert "no_checkpoint_search" in source
    assert "no_hyperparameter_sweep" in source
