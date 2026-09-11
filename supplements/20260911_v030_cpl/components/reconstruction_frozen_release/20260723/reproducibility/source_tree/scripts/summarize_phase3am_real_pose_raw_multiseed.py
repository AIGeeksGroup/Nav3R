from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_empirical_pose_robustness import (
    _scene_ids,
    _sha256,
    _validate_noisy_result,
    _validate_weights,
)
from scripts.summarize_phase3ai_real_pose_robustness import (
    DISTANCE_METRICS,
    GEOMETRY_METRICS,
    HIGHER_IS_BETTER,
    LOWER_IS_BETTER,
    _metrics,
    _validate_pairing,
)

TRAINING_SEEDS = {42, 123, 777}
NOISE_SEEDS = {20260721, 20260722, 20260723}


def _record(value: str) -> tuple[int, int, Path, Path]:
    parts = value.split("=", 3)
    if len(parts) != 4:
        raise argparse.ArgumentTypeError(
            "Expected TRAINING_SEED=NOISE_SEED=PARENT_METRICS=CANDIDATE_METRICS"
        )
    return int(parts[0]), int(parts[1]), Path(parts[2]), Path(parts[3])


def _verify_artifact(record: dict[str, object], path_key: str, hash_key: str) -> Path:
    path = Path(str(record[path_key]))
    if not path.is_file():
        raise ValueError(f"Missing frozen artifact: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != record[hash_key]:
        raise ValueError(f"Frozen artifact hash mismatch: {path}")
    return path


def _geometry_match(parent: dict[str, float], candidate: dict[str, float]) -> bool:
    return all(
        abs(candidate[key] - parent[key])
        <= max(1e-6, abs(parent[key]) * 1e-5)
        for key in GEOMETRY_METRICS
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--global-report", type=Path, required=True)
    parser.add_argument("--phase3ak-report", type=Path, required=True)
    parser.add_argument("--phase3al-report", type=Path, required=True)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--record", action="append", type=_record, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    global_report = json.loads(args.global_report.read_text(encoding="utf-8"))
    phase3ak = json.loads(args.phase3ak_report.read_text(encoding="utf-8"))
    phase3al = json.loads(args.phase3al_report.read_text(encoding="utf-8"))
    policy = json.loads(args.policy.read_text(encoding="utf-8"))
    if (
        global_report.get("all_seeds_eligible") is not True
        or set(map(int, global_report.get("required_seeds", []))) != TRAINING_SEEDS
        or global_report.get("camera_policy") != "input_both"
        or global_report.get("official_test_set_used") is not False
        or global_report.get(
            "aggregate_incremental_improvement_at_least_0_5_percent"
        )
        is not True
    ):
        raise ValueError("Phase3am requires the accepted Phase3ah three-seed report")
    if (
        phase3ak.get("accepted") is not False
        or phase3ak.get("acceptance", {}).get("material_raw_gain") is not True
        or phase3ak.get("acceptance", {}).get("reliability_gate") is not False
        or phase3ak.get("official_test_set_used") is not False
    ):
        raise ValueError("Phase3am activation requires the Phase3ak Raw/reliability split")
    if (
        phase3al.get("accepted") is not False
        or phase3al.get("early_stopped") is not True
        or phase3al.get("training_completed") is not True
        or phase3al.get("official_test_set_used") is not False
    ):
        raise ValueError("Phase3am activation requires the frozen Phase3al rejection")
    acceptance = policy.get("acceptance", {})
    selection = policy.get("selection_policy", {})
    if (
        policy.get("status") != "predeclared_before_evaluation"
        or acceptance.get("raw_accuracy_and_completeness_are_primary") is not True
        or acceptance.get(
            "local_gate_reliability_is_diagnostic_not_a_selection_gate"
        )
        is not True
        or float(
            acceptance.get(
                "maximum_pairwise_distance_metric_regression_fraction", -1
            )
        )
        != 0.005
        or any(
            selection.get(key) is not True
            for key in (
                "no_training",
                "no_checkpoint_search",
                "no_hyperparameter_sweep",
                "no_pose_scale_sweep",
            )
        )
        or policy.get("official_test_set_used") is not False
        or policy.get("navigation_allowed") is not False
    ):
        raise ValueError("Phase3am policy is incomplete or changed")

    parent_record = global_report["same_policy_phase1_provenance"]
    parent_weights = _verify_artifact(
        parent_record, "weights_path", "weights_sha256"
    )
    candidate_weights: dict[int, Path] = {}
    for training_seed in sorted(TRAINING_SEEDS):
        candidate_record = global_report["seed_artifact_provenance"][
            str(training_seed)
        ]
        candidate_weights[training_seed] = _verify_artifact(
            candidate_record, "weights_path", "weights_sha256"
        )

    expected_pairs = {
        (training_seed, noise_seed)
        for training_seed in TRAINING_SEEDS
        for noise_seed in NOISE_SEEDS
    }
    supplied_pairs = {(a, b) for a, b, _, _ in args.record}
    if len(args.record) != 9 or supplied_pairs != expected_pairs:
        raise ValueError("Phase3am requires exactly all 3x3 fixed evaluation pairs")

    expected_scenes = _scene_ids(args.scene_manifest)
    records: list[dict[str, object]] = []
    for training_seed, noise_seed, parent_path, candidate_path in sorted(
        args.record
    ):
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
            expected=parent_weights,
        )
        _validate_weights(
            candidate_config,
            metrics_path=candidate_path,
            expected=candidate_weights[training_seed],
        )
        _validate_pairing(
            parent_config,
            candidate_config,
            comparison_mode="global_candidate",
        )
        # Native Phase1 deliberately has no local confidence gate. Requiring
        # local-gate metrics here would reject the valid global-candidate
        # comparison before the Raw/geometry gates can be evaluated.
        parent = _metrics(parent_path, require_reliability=False)
        candidate = _metrics(candidate_path)
        ratios = {
            key: candidate[key] / max(parent[key], 1e-12)
            for key in LOWER_IS_BETTER + HIGHER_IS_BETTER
        }
        distance_gate = all(ratios[key] <= 1.005 for key in DISTANCE_METRICS)
        geometry_match = _geometry_match(parent, candidate)
        pair_gate = distance_gate and geometry_match
        records.append(
            {
                "training_seed": training_seed,
                "noise_seed": noise_seed,
                "parent_metrics": parent,
                "candidate_metrics": candidate,
                "candidate_over_parent_ratios": ratios,
                "raw_accuracy_improvement_fraction": 1.0 - ratios["raw_acc"],
                "raw_completeness_improvement_fraction": 1.0
                - ratios["raw_comp"],
                "distance_metric_guardrail": distance_gate,
                "geometry_match": geometry_match,
                "passed_pair_gate": pair_gate,
                "parent_path": str(parent_path.resolve()),
                "candidate_path": str(candidate_path.resolve()),
            }
        )

    per_training_seed: dict[str, dict[str, object]] = {}
    for training_seed in sorted(TRAINING_SEEDS):
        seed_records = [
            record
            for record in records
            if record["training_seed"] == training_seed
        ]
        raw_improvements = {
            key: 1.0
            - statistics.fmean(
                float(record["candidate_over_parent_ratios"][key])
                for record in seed_records
            )
            for key in ("raw_acc", "raw_comp")
        }
        passed = (
            all(bool(record["passed_pair_gate"]) for record in seed_records)
            and raw_improvements["raw_acc"] >= 0.005
            and raw_improvements["raw_comp"] >= 0.005
        )
        per_training_seed[str(training_seed)] = {
            "raw_improvements": raw_improvements,
            "passed": passed,
        }

    overall_raw_improvements = {
        key: 1.0
        - statistics.fmean(
            float(record["candidate_over_parent_ratios"][key])
            for record in records
        )
        for key in ("raw_acc", "raw_comp")
    }
    accepted = (
        all(bool(record["passed_pair_gate"]) for record in records)
        and all(
            bool(seed_summary["passed"])
            for seed_summary in per_training_seed.values()
        )
        and overall_raw_improvements["raw_acc"] >= 0.005
        and overall_raw_improvements["raw_comp"] >= 0.005
    )
    output = {
        "status": "complete",
        "accepted": accepted,
        "camera_policy": "input_both",
        "training_seeds": sorted(TRAINING_SEEDS),
        "training_horizon": 500,
        "checkpoint": 400,
        "pose_residual_sampling": "trajectory",
        "pose_residual_scale": 0.1,
        "noise_seeds": sorted(NOISE_SEEDS),
        "raw_accuracy_and_completeness_are_primary": True,
        "local_gate_reliability_is_diagnostic_not_a_selection_gate": True,
        "records": records,
        "per_training_seed": per_training_seed,
        "overall_raw_improvements": overall_raw_improvements,
        "official_test_set_used": False,
        "navigation_used": False,
        "artifacts": {
            "global_report": {
                "path": str(args.global_report.resolve()),
                "sha256": _sha256(args.global_report),
            },
            "phase3ak_report": {
                "path": str(args.phase3ak_report.resolve()),
                "sha256": _sha256(args.phase3ak_report),
            },
            "phase3al_report": {
                "path": str(args.phase3al_report.resolve()),
                "sha256": _sha256(args.phase3al_report),
            },
            "policy": {
                "path": str(args.policy.resolve()),
                "sha256": _sha256(args.policy),
            },
            "parent_weights": {
                "path": str(parent_weights.resolve()),
                "sha256": _sha256(parent_weights),
            },
            "candidate_weights": {
                str(seed): {
                    "path": str(candidate_weights[seed].resolve()),
                    "sha256": _sha256(candidate_weights[seed]),
                }
                for seed in sorted(candidate_weights)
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
                "evaluated_pairs": len(records),
                "overall_raw_improvements": overall_raw_improvements,
            }
        )
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
