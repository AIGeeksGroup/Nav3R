from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from pathlib import Path
from typing import Any


MODEL_KEYS = (
    "original_github_import",
    "project_phase1_baseline",
    "best_phase3am",
)
LOWER_METRICS = (
    "raw_acc",
    "raw_comp",
    "metric_acc",
    "metric_comp",
    "depth_scale_consistency",
    "depth_global_log_scale_error",
)
HIGHER_METRICS = ("raw_nc", "metric_nc")
PAIRING_FIELDS = (
    "data_root",
    "split",
    "scene_list_file",
    "kf_every",
    "max_views",
    "prior_source",
    "mvsplat_ckpt",
    "mvsplat_encoder_cfg",
    "mvsplat_near",
    "mvsplat_far",
    "mvsplat_adaptive_depth",
    "point_outlier_quantile",
    "geometry_camera_policy",
    "no_save_artifacts",
    "pose_noise_probability",
    "pose_noise_translation_std",
    "pose_noise_rotation_deg_std",
    "pose_residual_bank",
)


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _same_path(left: str | Path, right: str | Path) -> bool:
    return Path(left).resolve() == Path(right).resolve()


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "population_std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _verify_model(
    *,
    metrics_path: Path,
    policy: dict[str, Any],
    model_key: str,
    expected_scenes: list[str],
) -> dict[str, Any]:
    metrics = _load(metrics_path)
    config_path = metrics_path.with_name("run_config.json")
    config = _load(config_path)
    model_policy = policy[model_key]
    fixed = policy["fixed_official_evaluation"]

    records = metrics.get("scenes")
    if not isinstance(records, list):
        raise ValueError(f"{metrics_path} has no scenes list")
    scene_ids = [str(record.get("scene_id")) for record in records]
    if scene_ids != expected_scenes or len(scene_ids) != len(set(scene_ids)):
        raise ValueError(
            f"{model_key} scene list is not the frozen official manifest"
        )
    configured_scene_ids = config.get("scene_ids")
    if configured_scene_ids is not None and configured_scene_ids != expected_scenes:
        raise ValueError(f"{model_key} run_config scene_ids mismatch")

    expected_common = {
        "data_root": fixed["data_root"],
        "split": fixed["split"],
        "scene_list_file": fixed["scene_manifest"],
        "kf_every": fixed["kf_every"],
        "max_views": fixed["max_views"],
        "prior_source": fixed["prior_source"],
        "mvsplat_ckpt": fixed["mvsplat_checkpoint"],
        "mvsplat_encoder_cfg": fixed["mvsplat_encoder_config"],
        "mvsplat_near": fixed["mvsplat_near"],
        "mvsplat_far": fixed["mvsplat_far"],
        "mvsplat_adaptive_depth": fixed["mvsplat_adaptive_depth"],
        "point_outlier_quantile": fixed["point_outlier_quantile"],
        "geometry_camera_policy": fixed["geometry_camera_policy"],
        "no_save_artifacts": not fixed["save_artifacts"],
        "pose_noise_probability": 0.0,
        "pose_noise_translation_std": 0.0,
        "pose_noise_rotation_deg_std": 0.0,
        "pose_residual_bank": None,
    }
    mismatches = {
        key: {"expected": expected, "actual": config.get(key)}
        for key, expected in expected_common.items()
        if config.get(key) != expected
    }
    if mismatches:
        raise ValueError(f"{model_key} common config mismatch: {mismatches}")

    expected_model = {
        "in_chans": model_policy["in_chans"],
        "hint_confidence_mode": model_policy["hint_confidence_mode"],
        "local_hint_fusion": model_policy["local_hint_fusion"],
    }
    model_mismatches = {
        key: {"expected": expected, "actual": config.get(key)}
        for key, expected in expected_model.items()
        if config.get(key) != expected
    }
    if model_mismatches:
        raise ValueError(
            f"{model_key} model config mismatch: {model_mismatches}"
        )
    if not _same_path(config.get("weights", ""), model_policy["weights"]):
        raise ValueError(f"{model_key} run_config weights mismatch")

    weights_path = Path(model_policy["weights"])
    weights_sha256 = _sha256(weights_path)
    if weights_sha256 != model_policy["weights_sha256"]:
        raise ValueError(f"{model_key} weights hash mismatch")

    metric_summaries: dict[str, dict[str, float]] = {}
    for metric in LOWER_METRICS + HIGHER_METRICS:
        values = [float(record[metric]) for record in records]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"{model_key} has non-finite {metric}")
        metric_summaries[metric] = _summary(values)
        reported_mean = float(metrics["mean"][metric])
        if not math.isclose(
            metric_summaries[metric]["mean"],
            reported_mean,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(f"{model_key} reported mean mismatch: {metric}")

    return {
        "model_key": model_key,
        "model_policy": model_policy,
        "metrics": metric_summaries,
        "per_scene": records,
        "runtime": {
            "wall_clock_seconds": float(metrics["wall_clock_seconds"]),
            "total_views": int(metrics["total_views"]),
            "views_per_second": float(metrics["views_per_second"]),
            "peak_gpu_memory_mb": max(
                float(record["peak_gpu_memory_mb"]) for record in records
            ),
        },
        "artifacts": {
            "weights": {
                "path": str(weights_path.resolve()),
                "sha256": weights_sha256,
            },
            "metrics": {
                "path": str(metrics_path.resolve()),
                "sha256": _sha256(metrics_path),
            },
            "run_config": {
                "path": str(config_path.resolve()),
                "sha256": _sha256(config_path),
            },
        },
        "run_config": config,
    }


def _pairwise(
    *,
    candidate: dict[str, Any],
    reference: dict[str, Any],
) -> dict[str, Any]:
    ratios: dict[str, float] = {}
    relative_change_percent: dict[str, float] = {}
    improvement_percent: dict[str, float] = {}
    for metric in LOWER_METRICS + HIGHER_METRICS:
        candidate_value = candidate["metrics"][metric]["mean"]
        reference_value = reference["metrics"][metric]["mean"]
        ratio = candidate_value / reference_value
        ratios[metric] = ratio
        relative_change_percent[metric] = (ratio - 1.0) * 100.0
        if metric in LOWER_METRICS:
            improvement_percent[metric] = (1.0 - ratio) * 100.0
        else:
            improvement_percent[metric] = (ratio - 1.0) * 100.0
    return {
        "candidate": candidate["model_key"],
        "reference": reference["model_key"],
        "candidate_over_reference_ratios": ratios,
        "candidate_relative_change_percent": relative_change_percent,
        "improvement_percent_positive_is_better": improvement_percent,
    }


def _ranking(
    models: dict[str, dict[str, Any]], metric: str, *, lower: bool
) -> list[dict[str, Any]]:
    ranked = sorted(
        (
            {
                "model": key,
                "mean": value["metrics"][metric]["mean"],
            }
            for key, value in models.items()
        ),
        key=lambda item: item["mean"],
        reverse=not lower,
    )
    for rank, item in enumerate(ranked, start=1):
        item["rank"] = rank
    return ranked


def summarize(
    *,
    policy_path: Path,
    original_metrics: Path,
    baseline_metrics: Path,
    best_metrics: Path,
) -> dict[str, Any]:
    policy = _load(policy_path)
    if (
        policy.get("status")
        != "predeclared_before_threeway_official_evaluation"
        or policy.get("comparison_is_reporting_only") is not True
        or policy.get("model_selection_allowed") is not False
        or policy.get("training_or_tuning_after_results_allowed") is not False
        or policy["fixed_official_evaluation"].get("one_run_per_model")
        is not True
        or policy["fixed_official_evaluation"].get(
            "no_checkpoint_search"
        )
        is not True
        or policy["fixed_official_evaluation"].get(
            "no_hyperparameter_sweep"
        )
        is not True
        or policy.get("navigation_allowed") is not False
    ):
        raise ValueError("Three-way official policy is incomplete or changed")

    manifest_path = Path(
        policy["fixed_official_evaluation"]["scene_manifest"]
    )
    if (
        _sha256(manifest_path)
        != policy["fixed_official_evaluation"]["scene_manifest_sha256"]
    ):
        raise ValueError("Official scene manifest hash mismatch")
    expected_scenes = [
        line.strip()
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    if len(expected_scenes) != policy["fixed_official_evaluation"]["scene_count"]:
        raise ValueError("Official scene count mismatch")

    input_paths = {
        "original_github_import": original_metrics,
        "project_phase1_baseline": baseline_metrics,
        "best_phase3am": best_metrics,
    }
    models = {
        key: _verify_model(
            metrics_path=input_paths[key],
            policy=policy,
            model_key=key,
            expected_scenes=expected_scenes,
        )
        for key in MODEL_KEYS
    }

    reference_config = models["original_github_import"]["run_config"]
    pairing_mismatches: dict[str, dict[str, Any]] = {}
    for model_key in MODEL_KEYS[1:]:
        config = models[model_key]["run_config"]
        mismatches = {
            key: {
                "original_github_import": reference_config.get(key),
                model_key: config.get(key),
            }
            for key in PAIRING_FIELDS
            if reference_config.get(key) != config.get(key)
        }
        if mismatches:
            pairing_mismatches[model_key] = mismatches
    if pairing_mismatches:
        raise ValueError(
            f"Three-way official configs are not paired: {pairing_mismatches}"
        )

    pairwise = {
        "best_vs_original": _pairwise(
            candidate=models["best_phase3am"],
            reference=models["original_github_import"],
        ),
        "best_vs_phase1_baseline": _pairwise(
            candidate=models["best_phase3am"],
            reference=models["project_phase1_baseline"],
        ),
        "phase1_baseline_vs_original": _pairwise(
            candidate=models["project_phase1_baseline"],
            reference=models["original_github_import"],
        ),
    }
    rankings = {
        metric: _ranking(
            models,
            metric,
            lower=metric in LOWER_METRICS,
        )
        for metric in LOWER_METRICS + HIGHER_METRICS
    }

    report_models = {
        key: {
            field: value
            for field, value in model.items()
            if field != "run_config"
        }
        for key, model in models.items()
    }
    return {
        "status": "complete",
        "comparison_is_reporting_only": True,
        "model_selection_performed": False,
        "training_or_tuning_performed": False,
        "official_dataset": "HM3D",
        "scene_manifest": str(manifest_path.resolve()),
        "scene_manifest_sha256": _sha256(manifest_path),
        "scene_count": len(expected_scenes),
        "scene_ids": expected_scenes,
        "models": report_models,
        "pairwise": pairwise,
        "rankings": rankings,
        "all_pairing_fields_match": True,
        "pairing_fields": list(PAIRING_FIELDS),
        "policy": {
            "path": str(policy_path.resolve()),
            "sha256": _sha256(policy_path),
        },
        "decision": (
            "Report the frozen Phase3am model as the best reconstruction "
            "result; do not use this official comparison for further tuning."
        ),
        "navigation_used": False,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--best", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    report = summarize(
        policy_path=args.policy,
        original_metrics=args.original,
        baseline_metrics=args.baseline,
        best_metrics=args.best,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(args.output)
    print(
        json.dumps(
            {
                "status": report["status"],
                "best_vs_original": report["pairwise"][
                    "best_vs_original"
                ]["improvement_percent_positive_is_better"],
                "best_vs_phase1_baseline": report["pairwise"][
                    "best_vs_phase1_baseline"
                ]["improvement_percent_positive_is_better"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
