from __future__ import annotations

import argparse
import json
import statistics
from collections import defaultdict
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.select_input_camera_local_confidence import RELIABILITY_METRICS
from scripts.summarize_empirical_pose_robustness import (
    _degradation,
    _scene_ids,
    _sha256,
    _summarize,
    _validate_clean_weights,
    _validate_noisy_result,
    _validate_residual_bank_provenance,
    _validate_weights,
)


DISTANCE_METRICS = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
NORMAL_METRICS = ("raw_nc", "metric_nc")
GEOMETRY_METRICS = (
    "geometry_trajectory_ate_sim3",
    "geometry_trajectory_rpe_translation",
    "geometry_trajectory_rpe_rotation_deg",
    "geometry_trajectory_log_scale_drift",
    "geometry_trajectory_global_log_scale_error",
)
DEPTH_METRICS = ("depth_scale_consistency", "depth_global_log_scale_error")
LOWER_IS_BETTER = DISTANCE_METRICS + GEOMETRY_METRICS + DEPTH_METRICS
HIGHER_IS_BETTER = NORMAL_METRICS
SHARED_PAIRING_KEYS = (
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
    "geometry_camera_policy",
    "pose_residual_bank",
    "pose_residual_sampling",
    "pose_residual_scale",
    "pose_noise_seed",
    "pose_noise_probability",
)
MODEL_CONFIG_KEYS = (
    "in_chans",
    "hint_confidence_mode",
    "local_hint_fusion",
    "local_hint_hidden_dim",
)


def _pair(value: str) -> tuple[float, int, Path, Path]:
    parts = value.split("=", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "Expected SCALE=NOISE_SEED=PARENT_METRICS=CANDIDATE_METRICS"
        )
    return float(parts[0]), int(parts[1]), Path(parts[2]), Path(parts[3])


def _metrics(
    path: Path, *, require_reliability: bool = True
) -> dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    mean = payload.get("mean", {})
    required = set(LOWER_IS_BETTER + HIGHER_IS_BETTER)
    if require_reliability:
        required.update(RELIABILITY_METRICS)
    missing = sorted(required - set(mean))
    if missing:
        raise ValueError(f"Missing metrics {missing}: {path}")
    return {key: float(mean[key]) for key in required}


def _validate_pairing(
    parent: dict[str, Any],
    candidate: dict[str, Any],
    *,
    comparison_mode: str,
) -> None:
    for key in SHARED_PAIRING_KEYS:
        if key not in parent or key not in candidate:
            raise ValueError(f"Paired run config is missing {key}")
        if parent[key] != candidate[key]:
            raise ValueError(
                f"Paired run config mismatch for {key}: "
                f"{parent[key]!r} != {candidate[key]!r}"
            )
    shared_expected = {
        "split": "train",
        "geometry_camera_policy": "input_both",
        "pose_residual_sampling": "trajectory",
        "pose_noise_probability": 1.0,
    }
    for key, value in shared_expected.items():
        if parent.get(key) != value:
            raise ValueError(f"Invalid Phase3ai config {key}: {parent.get(key)!r}")
    if comparison_mode == "local_refinement":
        expected_parent = expected_candidate = {
            "in_chans": 6,
            "hint_confidence_mode": "mask_confidence",
            "local_hint_fusion": True,
            "local_hint_hidden_dim": 64,
        }
    elif comparison_mode == "global_candidate":
        expected_parent = {
            "in_chans": 5,
            "hint_confidence_mode": "binary",
            "local_hint_fusion": False,
            "local_hint_hidden_dim": 64,
        }
        expected_candidate = {
            "in_chans": 6,
            "hint_confidence_mode": "mask_confidence",
            "local_hint_fusion": True,
            "local_hint_hidden_dim": 64,
        }
    else:
        raise ValueError(f"Unknown Phase3ai comparison mode: {comparison_mode}")
    for role, config, expected in (
        ("parent", parent, expected_parent),
        ("candidate", candidate, expected_candidate),
    ):
        for key in MODEL_CONFIG_KEYS:
            if config.get(key) != expected[key]:
                raise ValueError(
                    f"Invalid Phase3ai {role} config {key}: {config.get(key)!r}"
                )


def _clean_metrics(path: Path) -> dict[str, float]:
    return _metrics(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-clean", type=Path, required=True)
    parser.add_argument("--candidate-clean", type=Path, required=True)
    parser.add_argument("--parent-weights", type=Path, required=True)
    parser.add_argument("--candidate-weights", type=Path, required=True)
    parser.add_argument("--residual-source-weights", type=Path, required=True)
    parser.add_argument("--local-report", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--residual-bank", type=Path, required=True)
    parser.add_argument("--pair", action="append", type=_pair, required=True)
    parser.add_argument("--required-scale", action="append", type=float, required=True)
    parser.add_argument("--required-seed", action="append", type=int, required=True)
    parser.add_argument("--acceptance-scale", type=float, default=0.1)
    parser.add_argument("--raw-tolerance", type=float, default=0.005)
    parser.add_argument("--nc-tolerance", type=float, default=0.01)
    parser.add_argument("--consistency-tolerance", type=float, default=0.05)
    parser.add_argument("--minimum-raw-improvement", type=float, default=0.005)
    parser.add_argument("--minimum-correlation-improvement", type=float, default=0.02)
    parser.add_argument("--minimum-gap-improvement", type=float, default=0.005)
    parser.add_argument(
        "--comparison-mode",
        choices=("local_refinement", "global_candidate"),
        default="local_refinement",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    for path in (
        args.parent_weights,
        args.candidate_weights,
        args.residual_source_weights,
        args.local_report,
    ):
        if not path.is_file():
            raise ValueError(f"Missing required artifact: {path}")
    _validate_clean_weights(args.parent_clean, args.parent_weights)
    _validate_clean_weights(args.candidate_clean, args.candidate_weights)
    parent_clean = _metrics(
        args.parent_clean,
        require_reliability=args.comparison_mode == "local_refinement",
    )
    candidate_clean = _clean_metrics(args.candidate_clean)
    candidate_clean_absolute_reliability = (
        candidate_clean["local_gate_confidence_error_correlation"] < 0.0
        and candidate_clean["local_gate_high_minus_low_error"] < 0.0
        and candidate_clean["local_gate_count"] > 0.0
    )
    scenes = _scene_ids(args.scene_manifest)
    if not scenes:
        raise ValueError("Scene manifest is empty")
    residual_provenance = _validate_residual_bank_provenance(
        args.residual_bank,
        expected_evaluation_scenes=scenes,
        expected_baseline_weights=args.residual_source_weights,
    )

    required_scales = set(args.required_scale)
    required_seeds = set(args.required_seed)
    if len(required_scales) != len(args.required_scale):
        raise ValueError("Required scales must be unique")
    if len(required_seeds) != len(args.required_seed) or len(required_seeds) < 3:
        raise ValueError("At least three unique noise seeds are required")
    if args.acceptance_scale not in required_scales:
        raise ValueError("Acceptance scale must be required")
    keys = [(scale, seed) for scale, seed, _, _ in args.pair]
    expected_keys = {
        (scale, seed) for scale in required_scales for seed in required_seeds
    }
    if len(keys) != len(set(keys)) or set(keys) != expected_keys:
        raise ValueError("Pairs must form the exact required scale/noise-seed grid")

    by_scale: dict[float, list[dict[str, Any]]] = defaultdict(list)
    for scale, seed, parent_path, candidate_path in args.pair:
        parent_config = _validate_noisy_result(
            parent_path, expected_scenes=scenes, scale=scale, seed=seed
        )
        candidate_config = _validate_noisy_result(
            candidate_path, expected_scenes=scenes, scale=scale, seed=seed
        )
        _validate_weights(
            parent_config, metrics_path=parent_path, expected=args.parent_weights
        )
        _validate_weights(
            candidate_config,
            metrics_path=candidate_path,
            expected=args.candidate_weights,
        )
        _validate_pairing(
            parent_config,
            candidate_config,
            comparison_mode=args.comparison_mode,
        )
        if Path(parent_config["pose_residual_bank"]).resolve() != args.residual_bank.resolve():
            raise ValueError("Noisy result uses a different residual bank")

        parent = _metrics(
            parent_path,
            require_reliability=args.comparison_mode == "local_refinement",
        )
        candidate = _metrics(candidate_path)
        ratios = {
            key: candidate[key] / max(parent[key], 1e-12)
            for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
        }
        depth_average_ratio = statistics.fmean(ratios[key] for key in DEPTH_METRICS)
        # input_both sends the exact same sampled external-pose trajectory to
        # both networks.  These metrics describe that shared camera path, not a
        # model-specific camera head, so any non-numerical difference is invalid.
        geometry_gate = all(
            abs(candidate[key] - parent[key])
            <= max(1e-6, abs(parent[key]) * 1e-5)
            for key in GEOMETRY_METRICS
        )
        geometry_average_ratio = statistics.fmean(
            ratios[key] for key in GEOMETRY_METRICS
        )
        candidate_absolute_reliability = (
            candidate["local_gate_confidence_error_correlation"] < 0.0
            and candidate["local_gate_high_minus_low_error"] < 0.0
            and candidate["local_gate_count"] == candidate_clean["local_gate_count"]
        )
        if args.comparison_mode == "local_refinement":
            correlation_improvement = (
                parent["local_gate_confidence_error_correlation"]
                - candidate["local_gate_confidence_error_correlation"]
            )
            gap_improvement = (
                parent["local_gate_high_minus_low_error"]
                - candidate["local_gate_high_minus_low_error"]
            )
            reliability_gate = (
                correlation_improvement >= -0.01
                and gap_improvement >= -0.002
                and candidate["local_gate_high_confidence_error"]
                <= parent["local_gate_high_confidence_error"] * 1.01
                and candidate["local_gate_count"] == parent["local_gate_count"]
            )
        else:
            correlation_improvement = None
            gap_improvement = None
            reliability_gate = candidate_absolute_reliability
        passed = (
            all(ratios[key] <= 1.0 + args.raw_tolerance for key in DISTANCE_METRICS)
            and all(ratios[key] >= 1.0 - args.nc_tolerance for key in NORMAL_METRICS)
            and all(
                ratios[key] <= 1.0 + args.consistency_tolerance
                for key in DEPTH_METRICS
            )
            and depth_average_ratio <= 1.0
            and geometry_gate
            and reliability_gate
        )
        by_scale[scale].append(
            {
                "noise_seed": seed,
                "parent_metrics": parent,
                "candidate_metrics": candidate,
                "candidate_over_parent_ratios": ratios,
                "parent_clean_to_noisy_degradation": {
                    key: _degradation(
                        parent[key],
                        parent_clean[key],
                        higher_is_better=key in HIGHER_IS_BETTER,
                    )
                    for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
                },
                "candidate_clean_to_noisy_degradation": {
                    key: _degradation(
                        candidate[key],
                        candidate_clean[key],
                        higher_is_better=key in HIGHER_IS_BETTER,
                    )
                    for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
                },
                "depth_average_ratio": depth_average_ratio,
                "geometry_gate": geometry_gate,
                "geometry_average_ratio": geometry_average_ratio,
                "correlation_improvement": correlation_improvement,
                "gap_improvement": gap_improvement,
                "candidate_absolute_reliability": candidate_absolute_reliability,
                "reliability_gate": reliability_gate,
                "passed_pair_gate": passed,
                "parent_path": str(parent_path),
                "candidate_path": str(candidate_path),
            }
        )

    scale_reports: dict[str, Any] = {}
    for scale, records in sorted(by_scale.items()):
        scale_reports[str(scale)] = {
            "records": sorted(records, key=lambda item: item["noise_seed"]),
            "all_pairs_pass": all(item["passed_pair_gate"] for item in records),
            "aggregate_ratios": {
                key: _summarize(
                    [item["candidate_over_parent_ratios"][key] for item in records]
                )
                for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
            },
        }

    acceptance = by_scale[args.acceptance_scale]
    raw_improvements = {
        key: 1.0
        - statistics.fmean(item["candidate_over_parent_ratios"][key] for item in acceptance)
        for key in ("raw_acc", "raw_comp")
    }
    material_raw_gain = max(raw_improvements.values()) >= args.minimum_raw_improvement
    if args.comparison_mode == "local_refinement":
        mean_correlation_improvement = statistics.fmean(
            item["correlation_improvement"] for item in acceptance
        )
        mean_gap_improvement = statistics.fmean(
            item["gap_improvement"] for item in acceptance
        )
        material_reliability_gain = (
            mean_correlation_improvement >= args.minimum_correlation_improvement
            or mean_gap_improvement >= args.minimum_gap_improvement
        )
        reliability_gate = material_reliability_gain
    else:
        mean_correlation_improvement = None
        mean_gap_improvement = None
        material_reliability_gain = None
        reliability_gate = (
            candidate_clean_absolute_reliability
            and all(item["candidate_absolute_reliability"] for item in acceptance)
        )
    accepted = (
        all(item["passed_pair_gate"] for item in acceptance)
        and material_raw_gain
        and reliability_gate
    )
    output = {
        "status": "complete",
        "accepted": accepted,
        "comparison_mode": args.comparison_mode,
        "camera_policy": "input_both",
        "pose_residual_sampling": "trajectory",
        "official_test_set_used": False,
        "parent_clean": parent_clean,
        "candidate_clean": candidate_clean,
        "acceptance": {
            "scale": args.acceptance_scale,
            "raw_improvements": raw_improvements,
            "material_raw_gain": material_raw_gain,
            "mean_correlation_improvement": mean_correlation_improvement,
            "mean_gap_improvement": mean_gap_improvement,
            "material_reliability_gain": material_reliability_gain,
            "candidate_clean_absolute_reliability": candidate_clean_absolute_reliability,
            "reliability_gate": reliability_gate,
        },
        "policy": {
            "all_acceptance_pairs_must_pass": True,
            "required_scales": sorted(required_scales),
            "required_noise_seeds_per_scale": sorted(required_seeds),
            "scale_noise_seed_pairs_must_be_unique": True,
            "minimum_raw_improvement": args.minimum_raw_improvement,
            "minimum_correlation_improvement": args.minimum_correlation_improvement,
            "minimum_gap_improvement": args.minimum_gap_improvement,
            "global_candidate_uses_absolute_reliability": True,
            "shared_external_pose_trajectory_must_match": True,
            "larger_scales_are_stress_diagnostics": True,
            "raw_accuracy_and_completeness_are_primary": True,
        },
        "scales": scale_reports,
        "residual_bank": residual_provenance,
        "artifacts": {
            "parent_weights": {
                "path": str(args.parent_weights.resolve()),
                "sha256": _sha256(args.parent_weights),
            },
            "candidate_weights": {
                "path": str(args.candidate_weights.resolve()),
                "sha256": _sha256(args.candidate_weights),
            },
            "residual_source_weights": {
                "path": str(args.residual_source_weights.resolve()),
                "sha256": _sha256(args.residual_source_weights),
            },
            "local_confidence_report": {
                "path": str(args.local_report.resolve()),
                "sha256": _sha256(args.local_report),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"accepted": accepted, "acceptance_pairs": len(acceptance)}))
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
