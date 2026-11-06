from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


REQUIRED_SEEDS = {42, 123, 777}
REQUIRED_NOISE_SEEDS = {20260721, 20260722, 20260723}


def _seed_spec(value: str) -> tuple[int, Path]:
    parts = value.split("=", 1)
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("Expected SEED=PER_SEED_REPORT")
    return int(parts[0]), Path(parts[1])


def _load(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected JSON object: {path}")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _summary(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "population_std": statistics.pstdev(values),
        "min": min(values),
        "max": max(values),
    }


def _artifact_matches(record: dict[str, Any]) -> bool:
    path = Path(record.get("path", ""))
    digest = record.get("sha256")
    return (
        path.is_file()
        and isinstance(digest, str)
        and _sha256(path) == digest
    )


def _metrics_artifact_matches(record: dict[str, Any]) -> bool:
    path = Path(record.get("path", ""))
    run_config = path.with_name("run_config.json")
    return (
        _artifact_matches(record)
        and run_config.is_file()
        and _sha256(run_config) == record.get("run_config_sha256")
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--seed", type=_seed_spec, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    policy = _load(args.policy)
    specs = dict(args.seed)
    if len(specs) != len(args.seed):
        raise ValueError("Duplicate training seed")
    if set(specs) != REQUIRED_SEEDS:
        raise ValueError(
            f"Training seeds must be {sorted(REQUIRED_SEEDS)}, got {sorted(specs)}"
        )
    if (
        policy.get("status")
        != "predeclared_while_phase3an_stage_b_is_running"
        or set(policy.get("required_training_seeds", [])) != REQUIRED_SEEDS
        or policy.get("official_test_set_used") is not False
        or policy.get("navigation_allowed") is not False
        or policy["validation"].get("complete_pair_count") != 9
        or policy["validation"].get("all_pairs_must_pass") is not True
        or policy["validation"].get(
            "both_material_reliability_improvements_required"
        )
        is not True
        or policy.get("training", {}).get("training_batches") != 100
        or policy.get("training", {}).get("evaluated_checkpoint") != 100
        or policy.get("training", {}).get("checkpoint_search") is not False
        or policy.get("no_hyperparameter_sweep") is not True
        or policy.get("provenance", {}).get(
            "every_seed_must_use_its_own_parent"
        )
        is not True
        or policy.get("provenance", {}).get(
            "three_candidate_weights_must_be_distinct"
        )
        is not True
        or policy.get("provenance", {}).get(
            "weights_configs_metrics_and_training_configs_must_be_sha256_recorded"
        )
        is not True
    ):
        raise ValueError("Phase3ao policy is incomplete or changed")

    seed_records = []
    all_pair_records = []
    candidate_weight_paths: set[Path] = set()
    candidate_weight_hashes: set[str] = set()
    for seed, report_path in sorted(specs.items()):
        report = _load(report_path)
        expected_parent = policy["parents"][str(seed)]
        records = report.get("acceptance_records", [])
        actual_noise_seeds = {
            int(record.get("noise_seed", -1)) for record in records
        }
        parent_artifact = report.get("artifacts", {}).get("parent_weights", {})
        candidate_artifact = report.get("artifacts", {}).get(
            "candidate_weights", {}
        )
        parent_training_artifact = report.get("artifacts", {}).get(
            "parent_training_config", {}
        )
        candidate_training_artifact = report.get("artifacts", {}).get(
            "candidate_training_config", {}
        )
        parent_clean_artifact = report.get("artifacts", {}).get(
            "parent_clean_metrics", {}
        )
        candidate_clean_artifact = report.get("artifacts", {}).get(
            "candidate_clean_metrics", {}
        )
        parent_path = Path(parent_artifact.get("path", ""))
        candidate_path = Path(candidate_artifact.get("path", ""))
        parent_hash = parent_artifact.get("sha256")
        candidate_hash = candidate_artifact.get("sha256")
        parent_matches = (
            parent_path.resolve() == Path(expected_parent["weights"]).resolve()
            and parent_hash == expected_parent["weights_sha256"]
            and parent_path.is_file()
            and _sha256(parent_path) == parent_hash
        )
        candidate_matches = (
            candidate_path.is_file()
            and _sha256(candidate_path) == candidate_hash
            and f"seed{seed}" in candidate_path.as_posix()
        )
        reported_seed_matches = report.get(
            "training_seed", 42 if seed == 42 else None
        ) == seed
        frozen_configs_and_clean_metrics = (
            _artifact_matches(parent_training_artifact)
            and _artifact_matches(candidate_training_artifact)
            and _metrics_artifact_matches(parent_clean_artifact)
            and _metrics_artifact_matches(candidate_clean_artifact)
        )
        pair_gates = []
        raw_improvements = []
        for record in records:
            candidate_metrics = record.get("candidate_metrics", {})
            correlation_improvement = float(
                record.get("correlation_improvement", float("-inf"))
            )
            gap_improvement = float(
                record.get("gap_improvement", float("-inf"))
            )
            both_material = (
                correlation_improvement
                >= float(
                    policy["validation"]["minimum_correlation_improvement"]
                )
                and gap_improvement
                >= float(policy["validation"]["minimum_gap_improvement"])
            )
            parent_metrics_path = Path(record.get("parent_path", ""))
            candidate_metrics_path = Path(record.get("candidate_path", ""))
            parent_run_config = parent_metrics_path.with_name(
                "run_config.json"
            )
            candidate_run_config = candidate_metrics_path.with_name(
                "run_config.json"
            )
            pair_provenance_valid = (
                parent_metrics_path.is_file()
                and candidate_metrics_path.is_file()
                and parent_run_config.is_file()
                and candidate_run_config.is_file()
                and _sha256(parent_metrics_path)
                == record.get("parent_sha256")
                and _sha256(candidate_metrics_path)
                == record.get("candidate_sha256")
                and _sha256(parent_run_config)
                == record.get("parent_run_config_sha256")
                and _sha256(candidate_run_config)
                == record.get("candidate_run_config_sha256")
            )
            passed = (
                record.get("passed_pair_gate") is True
                and both_material
                and pair_provenance_valid
                and float(
                    candidate_metrics.get(
                        "local_gate_confidence_error_correlation", 1.0
                    )
                )
                < 0.0
                and float(
                    candidate_metrics.get(
                        "local_gate_high_minus_low_error", 1.0
                    )
                )
                < 0.0
            )
            pair_gates.append(passed)
            ratios = record.get("candidate_over_parent_ratios", {})
            raw_improvements.append(
                {
                    "raw_acc": 1.0 - float(ratios["raw_acc"]),
                    "raw_comp": 1.0 - float(ratios["raw_comp"]),
                }
            )
            all_pair_records.append(
                {
                    "training_seed": seed,
                    "noise_seed": int(record["noise_seed"]),
                    "passed": passed,
                    "correlation_improvement": correlation_improvement,
                    "gap_improvement": gap_improvement,
                    "metrics_provenance_valid": pair_provenance_valid,
                    "raw_accuracy_improvement_fraction": raw_improvements[-1][
                        "raw_acc"
                    ],
                    "raw_completeness_improvement_fraction": raw_improvements[-1][
                        "raw_comp"
                    ],
                }
            )
        seed_passed = (
            report.get("accepted") is True
            and report.get("official_test_set_used") is False
            and report.get("clean", {}).get("passed_gate") is True
            and report.get("phase3an_pose_uncertainty_contract", {}).get(
                "passed"
            )
            is True
            and actual_noise_seeds == REQUIRED_NOISE_SEEDS
            and len(records) == 3
            and all(pair_gates)
            and parent_matches
            and candidate_matches
            and reported_seed_matches
            and frozen_configs_and_clean_metrics
        )
        candidate_weight_paths.add(candidate_path.resolve())
        candidate_weight_hashes.add(str(candidate_hash))
        seed_records.append(
            {
                "training_seed": seed,
                "passed": seed_passed,
                "parent_matches_policy": parent_matches,
                "candidate_provenance_valid": candidate_matches,
                "reported_training_seed_matches": reported_seed_matches,
                "configs_and_clean_metrics_provenance_valid": (
                    frozen_configs_and_clean_metrics
                ),
                "noise_seeds": sorted(actual_noise_seeds),
                "mean_raw_accuracy_improvement_fraction": statistics.fmean(
                    item["raw_acc"] for item in raw_improvements
                ),
                "mean_raw_completeness_improvement_fraction": statistics.fmean(
                    item["raw_comp"] for item in raw_improvements
                ),
                "report": str(report_path.resolve()),
                "report_sha256": _sha256(report_path),
                "candidate_weights": str(candidate_path.resolve()),
                "candidate_weights_sha256": candidate_hash,
            }
        )

    distinct_candidates = (
        len(candidate_weight_paths) == 3 and len(candidate_weight_hashes) == 3
    )
    accepted = (
        len(all_pair_records) == 9
        and all(record["passed"] for record in seed_records)
        and all(record["passed"] for record in all_pair_records)
        and distinct_candidates
    )
    raw_acc_values = [
        record["raw_accuracy_improvement_fraction"]
        for record in all_pair_records
    ]
    raw_comp_values = [
        record["raw_completeness_improvement_fraction"]
        for record in all_pair_records
    ]
    output = {
        "status": "complete_candidate" if accepted else "complete_no_candidate",
        "accepted": accepted,
        "required_training_seeds": sorted(REQUIRED_SEEDS),
        "required_noise_seeds": sorted(REQUIRED_NOISE_SEEDS),
        "evaluated_pair_count": len(all_pair_records),
        "all_nine_pairs_passed": accepted,
        "distinct_candidate_weights": distinct_candidates,
        "seeds": seed_records,
        "pairs": all_pair_records,
        "aggregate_raw_accuracy_improvement_fraction": _summary(raw_acc_values),
        "aggregate_raw_completeness_improvement_fraction": _summary(
            raw_comp_values
        ),
        "promotion": {
            "development_candidate_only": True,
            "phase3am_remains_official_baseline": True,
            "new_blind_holdout_required_for_replacement": True,
        },
        "policy": {
            "path": str(args.policy.resolve()),
            "sha256": _sha256(args.policy),
        },
        "official_test_set_used": False,
        "navigation_used": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "accepted": accepted,
                "evaluated_pair_count": len(all_pair_records),
            }
        )
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
