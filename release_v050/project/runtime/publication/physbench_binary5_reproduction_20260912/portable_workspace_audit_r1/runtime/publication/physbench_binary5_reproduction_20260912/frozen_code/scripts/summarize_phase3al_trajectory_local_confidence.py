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


def _pair(value: str) -> tuple[int, Path, Path]:
    parts = value.split("=", 2)
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            "Expected NOISE_SEED=PARENT_METRICS=CANDIDATE_METRICS"
        )
    return int(parts[0]), Path(parts[1]), Path(parts[2])


def _ratios(parent: dict[str, float], candidate: dict[str, float]) -> dict[str, float]:
    return {
        key: candidate[key] / max(parent[key], 1e-12)
        for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
    }


def _geometry_match(parent: dict[str, float], candidate: dict[str, float]) -> bool:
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


def _geometry_guardrails(ratios: dict[str, float]) -> tuple[bool, float]:
    depth_average_ratio = statistics.fmean(ratios[key] for key in DEPTH_METRICS)
    passed = (
        all(ratios[key] <= 1.005 for key in DISTANCE_METRICS)
        and all(ratios[key] >= 0.99 for key in HIGHER_IS_BETTER)
        and all(ratios[key] <= 1.05 for key in DEPTH_METRICS)
        and depth_average_ratio <= 1.0
    )
    return passed, depth_average_ratio


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent-clean", type=Path, required=True)
    parser.add_argument("--candidate-clean", type=Path, required=True)
    parser.add_argument("--parent-weights", type=Path, required=True)
    parser.add_argument("--candidate-weights", type=Path, required=True)
    parser.add_argument("--global-report", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--pair", action="append", type=_pair, required=True)
    parser.add_argument("--stage-a", type=Path)
    parser.add_argument("--pose-uncertainty-policy", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (args.stage_a is None) != (args.pose_uncertainty_policy is None):
        raise ValueError(
            "--stage-a and --pose-uncertainty-policy must be supplied together"
        )

    global_report = json.loads(args.global_report.read_text(encoding="utf-8"))
    if (
        global_report.get("all_seeds_eligible") is not True
        or set(map(str, global_report.get("required_seeds", [])))
        != {"42", "123", "777"}
        or global_report.get("official_test_set_used") is not False
        or global_report.get("camera_policy") != "input_both"
        or global_report.get("aggregate_incremental_improvement_at_least_0_5_percent")
        is not True
    ):
        raise ValueError("Phase3al requires the accepted Phase3ah global report")
    parent_provenance = global_report["seed_artifact_provenance"]["42"]
    if (
        Path(parent_provenance["weights_path"]).resolve()
        != args.parent_weights.resolve()
        or parent_provenance["weights_sha256"] != _sha256(args.parent_weights)
    ):
        raise ValueError("Phase3al parent does not match Phase3ah seed42")

    _validate_clean_weights(args.parent_clean, args.parent_weights)
    _validate_clean_weights(args.candidate_clean, args.candidate_weights)
    parent_clean = _metrics(args.parent_clean)
    candidate_clean = _metrics(args.candidate_clean)
    clean_ratios = _ratios(parent_clean, candidate_clean)
    clean_geometry_gate, clean_depth_average_ratio = _geometry_guardrails(clean_ratios)
    clean_gate = (
        clean_geometry_gate
        and _geometry_match(parent_clean, candidate_clean)
        and _absolute_reliability(candidate_clean)
    )

    expected_scenes = _scene_ids(args.scene_manifest)
    expected_seeds = {20260721, 20260722, 20260723}
    if len(args.pair) != 3 or {seed for seed, _, _ in args.pair} != expected_seeds:
        raise ValueError("Phase3al requires exactly the three fixed noise seeds")

    records = []
    for seed, parent_path, candidate_path in sorted(args.pair):
        parent_config = _validate_noisy_result(
            parent_path, expected_scenes=expected_scenes, scale=0.1, seed=seed
        )
        candidate_config = _validate_noisy_result(
            candidate_path, expected_scenes=expected_scenes, scale=0.1, seed=seed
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
        material_reliability = (
            correlation_improvement >= 0.02 or gap_improvement >= 0.005
        )
        reliability_gate = (
            _absolute_reliability(candidate)
            and material_reliability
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
                "noise_seed": seed,
                "parent_metrics": parent,
                "candidate_metrics": candidate,
                "candidate_over_parent_ratios": ratios,
                "depth_average_ratio": depth_average_ratio,
                "geometry_match": _geometry_match(parent, candidate),
                "correlation_improvement": correlation_improvement,
                "gap_improvement": gap_improvement,
                "material_reliability": material_reliability,
                "reliability_gate": reliability_gate,
                "passed_pair_gate": passed,
                "parent_path": str(parent_path),
                "candidate_path": str(candidate_path),
            }
        )

    aggregate_raw_improvements = {
        key: 1.0
        - statistics.fmean(
            record["candidate_over_parent_ratios"][key] for record in records
        )
        for key in ("raw_acc", "raw_comp")
    }
    phase3an_contract = None
    phase3an_contract_passed = True
    if args.stage_a is not None:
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
            "pose_uncertainty_min_scale": 0.2,
        }
        candidate_paths = [args.candidate_clean] + [
            candidate_path for _, _, candidate_path in sorted(args.pair)
        ]
        config_errors = {}
        signal_errors = {}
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
                signal_errors[str(metrics_path)] = "missing pose reliability metrics"
            elif metrics_path == args.candidate_clean:
                if any(abs(value - 1.0) > 1e-12 for value in reliability.values()):
                    signal_errors[str(metrics_path)] = reliability
            elif not (
                0.2 <= reliability["pose_hint_reliability_min"] < 1.0
                and 0.2 < reliability["pose_hint_reliability_mean"] < 1.0
                and reliability["pose_hint_reliability_max"] == 1.0
            ):
                signal_errors[str(metrics_path)] = reliability
        phase3an_contract_passed = (
            stage_a.get("accepted") is True
            and stage_a.get("official_test_set_used") is False
            and uncertainty_policy.get("status")
            == "predeclared_before_implementation_or_evaluation"
            and uncertainty_policy.get("official_test_set_used") is False
            and not config_errors
            and not signal_errors
        )
        phase3an_contract = {
            "passed": phase3an_contract_passed,
            "stage_a_accepted": stage_a.get("accepted"),
            "config_errors": config_errors,
            "signal_errors": signal_errors,
            "stage_a_sha256": _sha256(args.stage_a),
            "policy_sha256": _sha256(args.pose_uncertainty_policy),
        }

    accepted = (
        clean_gate
        and all(record["passed_pair_gate"] for record in records)
        and phase3an_contract_passed
    )
    output = {
        "status": "complete",
        "accepted": accepted,
        "training_pose_residual_sampling": "trajectory",
        "camera_policy": "input_both",
        "pose_residual_sampling": "trajectory",
        "pose_residual_scale": 0.1,
        "official_test_set_used": False,
        "clean": {
            "parent": parent_clean,
            "candidate": candidate_clean,
            "candidate_over_parent_ratios": clean_ratios,
            "depth_average_ratio": clean_depth_average_ratio,
            "passed_gate": clean_gate,
        },
        "acceptance_records": records,
        "aggregate_raw_improvements_vs_phase3ah": aggregate_raw_improvements,
        "policy": {
            "fixed_training_horizon": 100,
            "checkpoint_selection": False,
            "all_three_noise_seeds_must_pass": True,
            "clean_geometry_and_absolute_reliability_must_pass": True,
            "noisy_absolute_and_material_reliability_must_pass": True,
            "raw_accuracy_and_completeness_are_primary": True,
            "raw_material_gain_is_inherited_from_phase3ah": True,
        },
        "phase3an_pose_uncertainty_contract": phase3an_contract,
        "artifacts": {
            "global_report": {
                "path": str(args.global_report.resolve()),
                "sha256": _sha256(args.global_report),
            },
            "parent_weights": {
                "path": str(args.parent_weights.resolve()),
                "sha256": _sha256(args.parent_weights),
            },
            "candidate_weights": {
                "path": str(args.candidate_weights.resolve()),
                "sha256": _sha256(args.candidate_weights),
            },
            **(
                {
                    "stage_a": {
                        "path": str(args.stage_a.resolve()),
                        "sha256": _sha256(args.stage_a),
                    },
                    "pose_uncertainty_policy": {
                        "path": str(args.pose_uncertainty_policy.resolve()),
                        "sha256": _sha256(args.pose_uncertainty_policy),
                    },
                }
                if args.stage_a is not None
                else {}
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"accepted": accepted, "paired_runs": len(records)}))
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
