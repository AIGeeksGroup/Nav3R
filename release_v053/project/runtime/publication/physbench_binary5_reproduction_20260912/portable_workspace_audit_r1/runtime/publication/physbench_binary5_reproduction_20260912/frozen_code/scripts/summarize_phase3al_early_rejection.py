from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_phase3al_trajectory_local_confidence import (
    _absolute_reliability,
    _geometry_guardrails,
    _geometry_match,
    _metrics,
    _ratios,
    _validate_pairing,
)
from scripts.summarize_empirical_pose_robustness import (
    _scene_ids,
    _sha256,
    _validate_clean_weights,
    _validate_noisy_result,
    _validate_weights,
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Freeze an auditable Phase3al rejection as soon as one mandatory "
            "noise-seed pair fails. The Phase3al policy requires all three pairs."
        )
    )
    parser.add_argument("--parent-clean", type=Path, required=True)
    parser.add_argument("--candidate-clean", type=Path, required=True)
    parser.add_argument("--parent-weights", type=Path, required=True)
    parser.add_argument("--candidate-weights", type=Path, required=True)
    parser.add_argument("--global-report", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--noise-seed", type=int, required=True)
    parser.add_argument("--parent-noisy", type=Path, required=True)
    parser.add_argument("--candidate-noisy", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    global_report = json.loads(args.global_report.read_text(encoding="utf-8"))
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    if (
        global_report.get("all_seeds_eligible") is not True
        or global_report.get("camera_policy") != "input_both"
        or global_report.get("official_test_set_used") is not False
        or global_report.get(
            "aggregate_incremental_improvement_at_least_0_5_percent"
        )
        is not True
    ):
        raise ValueError("Phase3al requires the accepted Phase3ah global report")
    if (
        policy.get("status") != "predeclared_before_training"
        or policy.get("validation", {}).get("all_noise_seeds_must_pass") is not True
        or policy.get("selection_policy", {}).get("no_checkpoint_search") is not True
        or policy.get("official_test_set_used") is not False
    ):
        raise ValueError("Phase3al policy is missing mandatory rejection conditions")

    parent_provenance = global_report["seed_artifact_provenance"]["42"]
    if (
        Path(parent_provenance["weights_path"]).resolve()
        != args.parent_weights.resolve()
        or parent_provenance["weights_sha256"] != _sha256(args.parent_weights)
    ):
        raise ValueError("Phase3al parent does not match frozen Phase3ah seed42")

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
    parent_config = _validate_noisy_result(
        args.parent_noisy,
        expected_scenes=expected_scenes,
        scale=0.1,
        seed=args.noise_seed,
    )
    candidate_config = _validate_noisy_result(
        args.candidate_noisy,
        expected_scenes=expected_scenes,
        scale=0.1,
        seed=args.noise_seed,
    )
    _validate_weights(
        parent_config,
        metrics_path=args.parent_noisy,
        expected=args.parent_weights,
    )
    _validate_weights(
        candidate_config,
        metrics_path=args.candidate_noisy,
        expected=args.candidate_weights,
    )
    _validate_pairing(
        parent_config,
        candidate_config,
        comparison_mode="local_refinement",
    )

    parent = _metrics(args.parent_noisy)
    candidate = _metrics(args.candidate_noisy)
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
    absolute_reliability = _absolute_reliability(candidate)
    reliability_gate = (
        absolute_reliability
        and material_reliability
        and candidate["local_gate_high_confidence_error"]
        <= parent["local_gate_high_confidence_error"] * 1.01
    )
    pair_gate = (
        geometry_guardrails
        and _geometry_match(parent, candidate)
        and reliability_gate
    )
    if pair_gate:
        raise ValueError(
            "The supplied pair passed; early rejection is not logically justified"
        )

    output = {
        "status": "complete_no_candidate_early_rejection",
        "accepted": False,
        "early_stopped": True,
        "decision": (
            "The predeclared policy requires all three fixed noise-seed pairs "
            "to pass. The first completed pair failed, so acceptance became "
            "impossible and the remaining two evaluations were terminated."
        ),
        "training_completed": True,
        "training_seed": 42,
        "training_horizon": 100,
        "evaluated_checkpoint": 100,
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
            "geometry_match": _geometry_match(parent_clean, candidate_clean),
            "absolute_reliability": _absolute_reliability(candidate_clean),
            "passed_gate": clean_gate,
        },
        "failed_acceptance_record": {
            "noise_seed": args.noise_seed,
            "parent_metrics": parent,
            "candidate_metrics": candidate,
            "candidate_over_parent_ratios": ratios,
            "raw_accuracy_improvement_fraction": 1.0 - ratios["raw_acc"],
            "raw_completeness_improvement_fraction": 1.0 - ratios["raw_comp"],
            "depth_average_ratio": depth_average_ratio,
            "geometry_match": _geometry_match(parent, candidate),
            "geometry_guardrails": geometry_guardrails,
            "candidate_absolute_reliability": absolute_reliability,
            "correlation_improvement": correlation_improvement,
            "gap_improvement": gap_improvement,
            "material_reliability": material_reliability,
            "reliability_gate": reliability_gate,
            "passed_pair_gate": pair_gate,
            "parent_path": str(args.parent_noisy.resolve()),
            "candidate_path": str(args.candidate_noisy.resolve()),
        },
        "required_noise_seeds": [20260721, 20260722, 20260723],
        "completed_noise_seeds": [args.noise_seed],
        "skipped_after_irreversible_failure": [20260722, 20260723],
        "artifacts": {
            "global_report": {
                "path": str(args.global_report.resolve()),
                "sha256": _sha256(args.global_report),
            },
            "policy": {
                "path": str(args.policy.resolve()),
                "sha256": _sha256(args.policy),
            },
            "parent_weights": {
                "path": str(args.parent_weights.resolve()),
                "sha256": _sha256(args.parent_weights),
            },
            "candidate_weights": {
                "path": str(args.candidate_weights.resolve()),
                "sha256": _sha256(args.candidate_weights),
            },
            "candidate_clean": {
                "path": str(args.candidate_clean.resolve()),
                "sha256": _sha256(args.candidate_clean),
            },
            "candidate_noisy": {
                "path": str(args.candidate_noisy.resolve()),
                "sha256": _sha256(args.candidate_noisy),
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
                "accepted": False,
                "early_stopped": True,
                "failed_noise_seed": args.noise_seed,
                "candidate_absolute_reliability": absolute_reliability,
                "material_reliability": material_reliability,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
