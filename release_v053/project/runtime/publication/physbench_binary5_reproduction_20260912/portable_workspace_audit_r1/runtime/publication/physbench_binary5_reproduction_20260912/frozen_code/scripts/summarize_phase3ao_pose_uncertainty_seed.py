from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_phase3ai_real_pose_robustness import (
    DEPTH_METRICS,
    DISTANCE_METRICS,
    GEOMETRY_METRICS,
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    _metrics,
    _validate_pairing,
)
from scripts.summarize_empirical_pose_robustness import (
    _scene_ids,
    _sha256,
    _validate_clean_weights,
    _validate_noisy_result,
    _validate_weights,
)


REQUIRED_NOISE_SEEDS = {20260721, 20260722, 20260723}


def _pair(value: str) -> tuple[int, Path, Path]:
    parts = value.split("=", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "Expected NOISE_SEED=PARENT_METRICS=CANDIDATE_METRICS"
        )
    return int(parts[0]), Path(parts[1]), Path(parts[2])


def _ratios(
    parent: dict[str, float], candidate: dict[str, float]
) -> dict[str, float]:
    return {
        key: candidate[key] / max(parent[key], 1e-12)
        for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
    }


def _geometry_match(
    parent: dict[str, float], candidate: dict[str, float]
) -> bool:
    return all(
        abs(candidate[key] - parent[key])
        <= max(1e-6, abs(parent[key]) * 1e-5)
        for key in GEOMETRY_METRICS
    )


def _absolute_reliability(metrics: dict[str, float]) -> bool:
    return (
        metrics["local_gate_confidence_error_correlation"] < 0.0
        and metrics["local_gate_high_minus_low_error"] < 0.0
        and metrics["local_gate_count"] > 0.0
    )


def _geometry_guardrails(
    ratios: dict[str, float],
) -> tuple[bool, float]:
    depth_average_ratio = statistics.fmean(
        ratios[key] for key in DEPTH_METRICS
    )
    passed = (
        all(ratios[key] <= 1.005 for key in DISTANCE_METRICS)
        and all(ratios[key] >= 0.99 for key in HIGHER_IS_BETTER)
        and all(ratios[key] <= 1.05 for key in DEPTH_METRICS)
        and depth_average_ratio <= 1.0
    )
    return passed, depth_average_ratio


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--training-seed", type=int, required=True)
    parser.add_argument("--parent-clean", type=Path, required=True)
    parser.add_argument("--candidate-clean", type=Path, required=True)
    parser.add_argument("--parent-weights", type=Path, required=True)
    parser.add_argument("--candidate-weights", type=Path, required=True)
    parser.add_argument("--global-report", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--pair", action="append", type=_pair, required=True)
    parser.add_argument("--stage-a", type=Path, required=True)
    parser.add_argument(
        "--pose-uncertainty-policy", type=Path, required=True
    )
    parser.add_argument("--multiseed-policy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    global_report = json.loads(
        args.global_report.read_text(encoding="utf-8")
    )
    if (
        global_report.get("all_seeds_eligible") is not True
        or set(map(int, global_report.get("required_seeds", [])))
        != {42, 123, 777}
        or global_report.get("official_test_set_used") is not False
        or global_report.get("camera_policy") != "input_both"
        or global_report.get(
            "aggregate_incremental_improvement_at_least_0_5_percent"
        )
        is not True
    ):
        raise ValueError("Phase3ao requires the accepted Phase3ah report")
    if args.training_seed not in {42, 123, 777}:
        raise ValueError("Phase3ao training seed must be 42, 123, or 777")

    multiseed_policy = json.loads(
        args.multiseed_policy.read_text(encoding="utf-8")
    )
    policy_parent = multiseed_policy["parents"][str(args.training_seed)]
    parent_provenance = global_report["seed_artifact_provenance"][
        str(args.training_seed)
    ]
    parent_hash = _sha256(args.parent_weights)
    if (
        Path(parent_provenance["weights_path"]).resolve()
        != args.parent_weights.resolve()
        or parent_provenance["weights_sha256"] != parent_hash
        or Path(policy_parent["weights"]).resolve()
        != args.parent_weights.resolve()
        or policy_parent["weights_sha256"] != parent_hash
        or Path(policy_parent["clean_metrics"]).resolve()
        != args.parent_clean.resolve()
        or policy_parent["clean_metrics_sha256"]
        != _sha256(args.parent_clean)
    ):
        raise ValueError(
            "Phase3ao parent does not match this seed's frozen Phase3ah parent"
        )

    _validate_clean_weights(args.parent_clean, args.parent_weights)
    _validate_clean_weights(args.candidate_clean, args.candidate_weights)
    parent_clean = _metrics(args.parent_clean)
    candidate_clean = _metrics(args.candidate_clean)
    clean_ratios = _ratios(parent_clean, candidate_clean)
    clean_geometry_gate, clean_depth_average_ratio = _geometry_guardrails(
        clean_ratios
    )
    clean_gate = (
        clean_geometry_gate
        and _geometry_match(parent_clean, candidate_clean)
        and _absolute_reliability(candidate_clean)
    )

    expected_scenes = _scene_ids(args.scene_manifest)
    if (
        len(args.pair) != 3
        or {seed for seed, _, _ in args.pair} != REQUIRED_NOISE_SEEDS
    ):
        raise ValueError("Phase3ao requires exactly the three fixed noise seeds")

    records = []
    for noise_seed, parent_path, candidate_path in sorted(args.pair):
        parent_config = _validate_noisy_result(
            parent_path,
            expected_scenes=expected_scenes,
            scale=0.1,
            seed=noise_seed,
        )
        candidate_config = _validate_noisy_result(
            candidate_path,
            expected_scenes=expected_scenes,
            scale=0.1,
            seed=noise_seed,
        )
        _validate_weights(
            parent_config,
            metrics_path=parent_path,
            expected=args.parent_weights,
        )
        _validate_weights(
            candidate_config,
            metrics_path=candidate_path,
            expected=args.candidate_weights,
        )
        _validate_pairing(
            parent_config,
            candidate_config,
            comparison_mode="local_refinement",
        )
        parent = _metrics(parent_path)
        candidate = _metrics(candidate_path)
        ratios = _ratios(parent, candidate)
        geometry_guardrails, depth_average_ratio = _geometry_guardrails(ratios)
        correlation_improvement = (
            parent["local_gate_confidence_error_correlation"]
            - candidate["local_gate_confidence_error_correlation"]
        )
        gap_improvement = (
            parent["local_gate_high_minus_low_error"]
            - candidate["local_gate_high_minus_low_error"]
        )
        both_material = (
            correlation_improvement
            >= float(
                multiseed_policy["validation"][
                    "minimum_correlation_improvement"
                ]
            )
            and gap_improvement
            >= float(
                multiseed_policy["validation"]["minimum_gap_improvement"]
            )
        )
        reliability_gate = (
            _absolute_reliability(candidate)
            and both_material
            and candidate["local_gate_high_confidence_error"]
            <= parent["local_gate_high_confidence_error"] * 1.01
        )
        passed = (
            geometry_guardrails
            and _geometry_match(parent, candidate)
            and reliability_gate
        )
        records.append(
            {
                "noise_seed": noise_seed,
                "parent_metrics": parent,
                "candidate_metrics": candidate,
                "candidate_over_parent_ratios": ratios,
                "depth_average_ratio": depth_average_ratio,
                "geometry_match": _geometry_match(parent, candidate),
                "correlation_improvement": correlation_improvement,
                "gap_improvement": gap_improvement,
                "both_material_reliability_improvements": both_material,
                "reliability_gate": reliability_gate,
                "passed_pair_gate": passed,
                "parent_path": str(parent_path.resolve()),
                "parent_sha256": _sha256(parent_path),
                "parent_run_config_sha256": _sha256(
                    parent_path.with_name("run_config.json")
                ),
                "candidate_path": str(candidate_path.resolve()),
                "candidate_sha256": _sha256(candidate_path),
                "candidate_run_config_sha256": _sha256(
                    candidate_path.with_name("run_config.json")
                ),
            }
        )

    stage_a = json.loads(args.stage_a.read_text(encoding="utf-8"))
    uncertainty_policy = json.loads(
        args.pose_uncertainty_policy.read_text(encoding="utf-8")
    )
    signal = uncertainty_policy["uncertainty_signal"]
    expected_config = {
        "pose_uncertainty_local_fusion": True,
        "pose_uncertainty_translation_reference": float(
            signal["translation_reference_m"]
        ),
        "pose_uncertainty_rotation_reference_deg": float(
            signal["rotation_reference_deg"]
        ),
        "pose_uncertainty_min_scale": float(
            multiseed_policy["training"]["pose_uncertainty_min_scale"]
        ),
    }
    candidate_paths = [args.candidate_clean] + [
        candidate_path for _, _, candidate_path in sorted(args.pair)
    ]
    config_errors: dict[str, object] = {}
    signal_errors: dict[str, object] = {}
    for metrics_path in candidate_paths:
        config_path = metrics_path.with_name("run_config.json")
        config = json.loads(config_path.read_text(encoding="utf-8"))
        for key, expected in expected_config.items():
            if config.get(key) != expected:
                config_errors.setdefault(str(config_path), {})[key] = {
                    "actual": config.get(key),
                    "expected": expected,
                }
        mean = json.loads(metrics_path.read_text(encoding="utf-8")).get(
            "mean", {}
        )
        reliability = {
            key: float(mean[key])
            for key in (
                "pose_hint_reliability_mean",
                "pose_hint_reliability_min",
                "pose_hint_reliability_max",
            )
            if key in mean
        }
        if len(reliability) != 3:
            signal_errors[str(metrics_path)] = (
                "missing pose reliability metrics"
            )
        elif metrics_path == args.candidate_clean:
            if any(
                abs(value - 1.0) > 1e-12 for value in reliability.values()
            ):
                signal_errors[str(metrics_path)] = reliability
        elif not (
            0.2 <= reliability["pose_hint_reliability_min"] < 1.0
            and 0.2 < reliability["pose_hint_reliability_mean"] < 1.0
            and reliability["pose_hint_reliability_max"] == 1.0
        ):
            signal_errors[str(metrics_path)] = reliability
    contract_passed = (
        stage_a.get("accepted") is True
        and stage_a.get("official_test_set_used") is False
        and uncertainty_policy.get("status")
        == "predeclared_before_implementation_or_evaluation"
        and uncertainty_policy.get("official_test_set_used") is False
        and multiseed_policy.get("status")
        == "predeclared_while_phase3an_stage_b_is_running"
        and multiseed_policy.get("official_test_set_used") is False
        and multiseed_policy.get("navigation_allowed") is False
        and not config_errors
        and not signal_errors
    )
    contract = {
        "passed": contract_passed,
        "stage_a_accepted": stage_a.get("accepted"),
        "config_errors": config_errors,
        "signal_errors": signal_errors,
        "stage_a_sha256": _sha256(args.stage_a),
        "pose_uncertainty_policy_sha256": _sha256(
            args.pose_uncertainty_policy
        ),
        "multiseed_policy_sha256": _sha256(args.multiseed_policy),
    }
    accepted = (
        clean_gate
        and all(record["passed_pair_gate"] for record in records)
        and contract_passed
    )
    parent_training_config = (
        args.parent_weights.parent / "training_config.yaml"
    )
    candidate_training_config = (
        args.candidate_weights.parent / "training_config.yaml"
    )
    if (
        not parent_training_config.is_file()
        or not candidate_training_config.is_file()
    ):
        raise ValueError("Phase3ao requires both frozen training configs")
    output = {
        "status": "complete",
        "accepted": accepted,
        "training_seed": args.training_seed,
        "training_pose_residual_sampling": "trajectory",
        "camera_policy": "input_both",
        "pose_residual_sampling": "trajectory",
        "pose_residual_scale": 0.1,
        "official_test_set_used": False,
        "navigation_used": False,
        "clean": {
            "parent": parent_clean,
            "candidate": candidate_clean,
            "candidate_over_parent_ratios": clean_ratios,
            "depth_average_ratio": clean_depth_average_ratio,
            "passed_gate": clean_gate,
        },
        "acceptance_records": records,
        "aggregate_raw_improvements_vs_phase3ah": {
            key: 1.0
            - statistics.fmean(
                record["candidate_over_parent_ratios"][key]
                for record in records
            )
            for key in ("raw_acc", "raw_comp")
        },
        "phase3an_pose_uncertainty_contract": contract,
        "artifacts": {
            "global_report": {
                "path": str(args.global_report.resolve()),
                "sha256": _sha256(args.global_report),
            },
            "parent_weights": {
                "path": str(args.parent_weights.resolve()),
                "sha256": parent_hash,
            },
            "candidate_weights": {
                "path": str(args.candidate_weights.resolve()),
                "sha256": _sha256(args.candidate_weights),
            },
            "parent_training_config": {
                "path": str(parent_training_config.resolve()),
                "sha256": _sha256(parent_training_config),
            },
            "candidate_training_config": {
                "path": str(candidate_training_config.resolve()),
                "sha256": _sha256(candidate_training_config),
            },
            "parent_clean_metrics": {
                "path": str(args.parent_clean.resolve()),
                "sha256": _sha256(args.parent_clean),
                "run_config_sha256": _sha256(
                    args.parent_clean.with_name("run_config.json")
                ),
            },
            "candidate_clean_metrics": {
                "path": str(args.candidate_clean.resolve()),
                "sha256": _sha256(args.candidate_clean),
                "run_config_sha256": _sha256(
                    args.candidate_clean.with_name("run_config.json")
                ),
            },
            "scene_manifest": {
                "path": str(args.scene_manifest.resolve()),
                "sha256": _sha256(args.scene_manifest),
            },
            "stage_a": {
                "path": str(args.stage_a.resolve()),
                "sha256": _sha256(args.stage_a),
            },
            "pose_uncertainty_policy": {
                "path": str(args.pose_uncertainty_policy.resolve()),
                "sha256": _sha256(args.pose_uncertainty_policy),
            },
            "multiseed_policy": {
                "path": str(args.multiseed_policy.resolve()),
                "sha256": _sha256(args.multiseed_policy),
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "accepted": accepted,
                "training_seed": args.training_seed,
                "paired_runs": len(records),
            }
        )
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
