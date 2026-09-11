from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean, pstdev
from typing import Dict


LOWER_IS_BETTER = (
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
HIGHER_IS_BETTER = ("raw_nc", "metric_nc")
CONSISTENCY_METRICS = LOWER_IS_BETTER[4:]
PAIRING_CONFIG_KEYS = (
    "split",
    "data_root",
    "scene_list_file",
    "kf_every",
    "max_views",
    "prior_source",
    "mvsplat_near",
    "mvsplat_far",
    "point_outlier_quantile",
    "mvsplat_adaptive_depth",
    "pose_residual_bank",
    "pose_residual_scale",
    "pose_noise_seed",
    "pose_noise_probability",
)


def _mean_metrics(path: Path) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    metrics = payload.get("mean", {})
    required = set(LOWER_IS_BETTER) | set(HIGHER_IS_BETTER)
    missing = sorted(required - set(metrics))
    if missing:
        raise ValueError(f"Missing metrics {missing}: {path}")
    return {key: float(metrics[key]) for key in required}


def _validate_noisy_result(
    path: Path,
    *,
    expected_scenes: list[str],
    scale: float,
    seed: int,
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    scenes = [str(item["scene_id"]) for item in payload.get("scenes", [])]
    if scenes != expected_scenes and set(scenes) != set(expected_scenes):
        raise ValueError(f"Scene mismatch: {path}")
    config_path = path.with_name("run_config.json")
    if not config_path.exists():
        raise ValueError(f"Missing run_config.json beside {path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split") != "train":
        raise ValueError(f"Robustness result must use split=train: {path}")
    if abs(float(config.get("pose_residual_scale", -1.0)) - scale) > 1e-12:
        raise ValueError(f"Pose residual scale mismatch: {path}")
    if int(config.get("pose_noise_seed", -1)) != seed:
        raise ValueError(f"Pose noise seed mismatch: {path}")
    if abs(float(config.get("pose_noise_probability", -1.0)) - 1.0) > 1e-12:
        raise ValueError(f"Pose noise probability must be 1.0: {path}")
    if not config.get("pose_residual_bank"):
        raise ValueError(f"Pose residual bank is not recorded: {path}")
    return config


def _validate_paired_configs(
    baseline: dict,
    candidate: dict,
    *,
    baseline_path: Path,
    candidate_path: Path,
) -> None:
    for key in PAIRING_CONFIG_KEYS:
        if key not in baseline or key not in candidate:
            raise ValueError(
                f"Paired run config is missing {key}: {baseline_path}, {candidate_path}"
            )
        if baseline[key] != candidate[key]:
            raise ValueError(
                f"Paired run config mismatch for {key}: "
                f"{baseline[key]!r} != {candidate[key]!r}"
            )


def _validate_weights(config: dict, *, metrics_path: Path, expected: Path) -> None:
    recorded = config.get("weights")
    if not recorded or Path(recorded).resolve() != expected.resolve():
        raise ValueError(
            f"Weights provenance mismatch: {metrics_path}: "
            f"{recorded!r} != {str(expected.resolve())!r}"
        )


def _validate_clean_weights(metrics_path: Path, expected: Path) -> None:
    config_path = metrics_path.with_name("run_config.json")
    if not config_path.is_file():
        raise ValueError(f"Missing clean run_config.json beside {metrics_path}")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    _validate_weights(config, metrics_path=metrics_path, expected=expected)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _scene_ids(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]


def _validate_residual_bank_provenance(
    path: Path,
    *,
    expected_evaluation_scenes: list[str],
    expected_baseline_weights: Path,
) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or payload.get("source_split") != "train":
        raise ValueError("Residual bank must declare source_split=train")
    source_manifest_value = payload.get("source_scene_list_file")
    if not source_manifest_value:
        raise ValueError("Residual bank lacks its source scene manifest")
    source_manifest = Path(source_manifest_value)
    if not source_manifest.is_file():
        raise ValueError(f"Residual-bank source manifest is missing: {source_manifest}")
    source_scenes = _scene_ids(source_manifest)
    bank_scenes = [str(item) for item in payload.get("scene_ids", [])]
    if not source_scenes or set(bank_scenes) != set(source_scenes):
        raise ValueError("Residual-bank scene IDs do not match the source manifest")
    if set(source_scenes) & set(expected_evaluation_scenes):
        raise ValueError("Residual-bank calibration scenes overlap evaluation scenes")
    residuals = payload.get("residuals")
    if not isinstance(residuals, list) or not residuals:
        raise ValueError("Residual bank contains no empirical residuals")
    if int(payload.get("residual_count", -1)) != len(residuals):
        raise ValueError("Residual-bank residual_count does not match its records")
    if any(str(record.get("scene_id")) not in set(source_scenes) for record in residuals):
        raise ValueError("Residual bank contains a record from an undeclared scene")
    recorded_weights = payload.get("weights")
    if not recorded_weights or Path(recorded_weights).resolve() != expected_baseline_weights.resolve():
        raise ValueError("Residual bank was produced by different baseline weights")
    return {
        "path": str(path),
        "sha256": _sha256(path),
        "source_split": "train",
        "source_scene_manifest": str(source_manifest),
        "source_scene_manifest_sha256": _sha256(source_manifest),
        "source_scene_count": len(source_scenes),
        "residual_count": len(residuals),
        "disjoint_from_evaluation_scenes": True,
        "source_weights": str(Path(recorded_weights).resolve()),
    }


def _pair(value: str) -> tuple[float, int, Path, Path]:
    parts = value.split("=", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "Expected SCALE=SEED=BASELINE_METRICS=CANDIDATE_METRICS"
        )
    return float(parts[0]), int(parts[1]), Path(parts[2]), Path(parts[3])


def _degradation(noisy: float, clean: float, *, higher_is_better: bool) -> float:
    ratio = noisy / max(clean, 1e-12)
    return (1.0 - ratio) if higher_is_better else (ratio - 1.0)


def _summarize(values: list[float]) -> dict[str, float]:
    return {
        "mean": mean(values),
        "population_std": pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-clean", type=Path, required=True)
    parser.add_argument("--candidate-clean", type=Path, required=True)
    parser.add_argument("--baseline-weights", type=Path, required=True)
    parser.add_argument("--candidate-weights", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--residual-bank", type=Path)
    parser.add_argument("--pair", action="append", type=_pair, required=True)
    parser.add_argument("--required-scale", action="append", type=float, required=True)
    parser.add_argument("--required-seed", action="append", type=int, required=True)
    parser.add_argument("--acceptance-scale", type=float, default=0.1)
    parser.add_argument("--raw-tolerance", type=float, default=0.005)
    parser.add_argument("--nc-tolerance", type=float, default=0.01)
    parser.add_argument("--consistency-tolerance", type=float, default=0.05)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    if not args.baseline_weights.is_file() or not args.candidate_weights.is_file():
        raise ValueError("Baseline and candidate weights must both exist")
    _validate_clean_weights(args.baseline_clean, args.baseline_weights)
    _validate_clean_weights(args.candidate_clean, args.candidate_weights)
    baseline_clean = _mean_metrics(args.baseline_clean)
    candidate_clean = _mean_metrics(args.candidate_clean)
    expected_scenes = _scene_ids(args.scene_manifest)
    if not expected_scenes:
        raise ValueError(f"Scene manifest is empty: {args.scene_manifest}")
    residual_bank_provenance = None
    if args.residual_bank is not None:
        if not args.residual_bank.is_file():
            raise ValueError(f"Residual bank is missing: {args.residual_bank}")
        residual_bank_provenance = _validate_residual_bank_provenance(
            args.residual_bank,
            expected_evaluation_scenes=expected_scenes,
            expected_baseline_weights=args.baseline_weights,
        )
    required_scales = set(args.required_scale)
    required_seeds = set(args.required_seed)
    if len(required_scales) != len(args.required_scale):
        raise ValueError("Required scales must be unique")
    if len(required_seeds) != len(args.required_seed):
        raise ValueError("Required seeds must be unique")
    if len(required_seeds) < 3:
        raise ValueError("At least three independent required seeds are needed")
    pair_keys = [(scale, seed) for scale, seed, _, _ in args.pair]
    if len(set(pair_keys)) != len(pair_keys):
        raise ValueError("Every scale/seed pair must be unique")
    observed_scales = {scale for scale, _, _, _ in args.pair}
    if observed_scales != required_scales:
        raise ValueError(
            f"Scale set must be {sorted(required_scales)}, got {sorted(observed_scales)}"
        )
    if args.acceptance_scale not in required_scales:
        raise ValueError("Acceptance scale must be one of the required scales")
    for scale in sorted(observed_scales):
        observed_seeds = {
            seed for pair_scale, seed, _, _ in args.pair if pair_scale == scale
        }
        if observed_seeds != required_seeds:
            raise ValueError(
                f"Seed set for scale {scale} must be {sorted(required_seeds)}, "
                f"got {sorted(observed_seeds)}"
            )
    by_scale: dict[float, list[dict]] = defaultdict(list)

    for scale, seed, baseline_path, candidate_path in args.pair:
        baseline_config = _validate_noisy_result(
            baseline_path, expected_scenes=expected_scenes, scale=scale, seed=seed
        )
        candidate_config = _validate_noisy_result(
            candidate_path, expected_scenes=expected_scenes, scale=scale, seed=seed
        )
        _validate_weights(
            baseline_config,
            metrics_path=baseline_path,
            expected=args.baseline_weights,
        )
        _validate_weights(
            candidate_config,
            metrics_path=candidate_path,
            expected=args.candidate_weights,
        )
        _validate_paired_configs(
            baseline_config,
            candidate_config,
            baseline_path=baseline_path,
            candidate_path=candidate_path,
        )
        baseline = _mean_metrics(baseline_path)
        candidate = _mean_metrics(candidate_path)
        ratios = {
            key: candidate[key] / max(baseline[key], 1e-12)
            for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER)
        }
        consistency_average_ratio = mean(ratios[key] for key in CONSISTENCY_METRICS)
        passed = (
            all(ratios[key] <= 1.0 + args.raw_tolerance for key in LOWER_IS_BETTER[:4])
            and all(ratios[key] >= 1.0 - args.nc_tolerance for key in HIGHER_IS_BETTER)
            and all(
                ratios[key] <= 1.0 + args.consistency_tolerance
                for key in CONSISTENCY_METRICS
            )
            and consistency_average_ratio <= 1.0
        )
        baseline_degradation = {
            key: _degradation(
                baseline[key],
                baseline_clean[key],
                higher_is_better=key in HIGHER_IS_BETTER,
            )
            for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER)
        }
        candidate_degradation = {
            key: _degradation(
                candidate[key],
                candidate_clean[key],
                higher_is_better=key in HIGHER_IS_BETTER,
            )
            for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER)
        }
        by_scale[scale].append(
            {
                "seed": seed,
                "baseline_metrics": baseline,
                "candidate_metrics": candidate,
                "candidate_over_baseline_ratios": ratios,
                "baseline_clean_to_noisy_degradation": baseline_degradation,
                "candidate_clean_to_noisy_degradation": candidate_degradation,
                "consistency_average_ratio": consistency_average_ratio,
                "passed_pair_gate": passed,
                "baseline_path": str(baseline_path),
                "candidate_path": str(candidate_path),
            }
        )

    scales = {}
    acceptance_records = []
    for scale, records in sorted(by_scale.items()):
        if abs(scale - args.acceptance_scale) < 1e-12:
            acceptance_records.extend(records)
        aggregates = {}
        for key in (*LOWER_IS_BETTER, *HIGHER_IS_BETTER):
            aggregates[key] = {
                "baseline": _summarize([item["baseline_metrics"][key] for item in records]),
                "candidate": _summarize([item["candidate_metrics"][key] for item in records]),
                "candidate_over_baseline_ratio": _summarize(
                    [item["candidate_over_baseline_ratios"][key] for item in records]
                ),
            }
        scales[str(scale)] = {
            "records": sorted(records, key=lambda item: item["seed"]),
            "aggregates": aggregates,
            "all_pairs_pass": all(item["passed_pair_gate"] for item in records),
        }

    if not acceptance_records:
        raise ValueError(f"No pairs found for acceptance scale {args.acceptance_scale}")
    accepted = all(item["passed_pair_gate"] for item in acceptance_records)
    if args.residual_bank is not None:
        expected_bank = str(args.residual_bank)
        for scale_records in by_scale.values():
            for record in scale_records:
                for metrics_key in ("baseline_path", "candidate_path"):
                    metrics_path = Path(record[metrics_key])
                    config = json.loads(
                        metrics_path.with_name("run_config.json").read_text(encoding="utf-8")
                    )
                    if config.get("pose_residual_bank") != expected_bank:
                        raise ValueError(
                            f"Residual bank mismatch: {metrics_path} records "
                            f"{config.get('pose_residual_bank')!r}, expected {expected_bank!r}"
                        )
    output = {
        "policy": {
            "acceptance_scale": args.acceptance_scale,
            "raw_and_metric_distance_tolerance": args.raw_tolerance,
            "normal_consistency_tolerance": args.nc_tolerance,
            "per_consistency_metric_tolerance": args.consistency_tolerance,
            "consistency_average_must_not_regress": True,
            "all_acceptance_scale_seeds_must_pass": True,
            "required_scales": sorted(required_scales),
            "required_seeds_per_scale": sorted(required_seeds),
            "scale_seed_pairs_must_be_unique": True,
            "larger_scales_are_stress_diagnostics": True,
        },
        "baseline_clean": baseline_clean,
        "candidate_clean": candidate_clean,
        "weights": {
            "baseline": {
                "path": str(args.baseline_weights.resolve()),
                "sha256": _sha256(args.baseline_weights),
            },
            "candidate": {
                "path": str(args.candidate_weights.resolve()),
                "sha256": _sha256(args.candidate_weights),
            },
        },
        "residual_bank": residual_bank_provenance,
        "scales": scales,
        "accepted": accepted,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"accepted": accepted, "acceptance_pairs": len(acceptance_records)}))
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
