from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


DATASETS = ("7scenes", "NRGBD")
LOWER_METRICS = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
HIGHER_METRICS = ("raw_nc", "metric_nc")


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


def _verify_run(
    root: Path,
    *,
    model_policy: dict[str, Any],
    manifest: dict[str, Any],
    manifest_path: Path,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    run_config_path = root / "run_config.json"
    completed_path = root / "completed.json"
    run_config = _load(run_config_path)
    completed = _load(completed_path)
    expected_total = int(manifest["total_sequence_count"])
    weights = Path(run_config["weights"])
    if (
        not weights.is_file()
        or _sha256(weights) != model_policy["weights_sha256"]
        or weights.resolve() != Path(model_policy["weights"]).resolve()
        or int(run_config["in_chans"]) != int(model_policy["in_chans"])
        or run_config["hint_confidence_mode"]
        != model_policy["hint_confidence_mode"]
        or bool(run_config["local_hint_fusion"])
        != bool(model_policy["local_hint_fusion"])
        or run_config["geometry_camera_policy"] != "input_both"
        or run_config["external_manifest_sha256"]
        != _sha256(manifest_path)
        or completed.get("completed") is not True
        or completed.get("sequence_count") != expected_total
        or completed.get("official_hm3d_test_set_used") is not False
        or completed.get("navigation_used") is not False
    ):
        raise ValueError(f"Invalid external blind run: {root}")

    results = {}
    for dataset in DATASETS:
        metrics_path = root / dataset / "metrics.json"
        metrics = _load(metrics_path)
        expected_sequences = set(
            manifest["datasets"][dataset]["sequences"]
        )
        records = metrics.get("per_scene", [])
        actual_sequences = {record["scene_id"] for record in records}
        if (
            len(records) != len(expected_sequences)
            or actual_sequences != expected_sequences
            or metrics.get("sequence_count") != len(expected_sequences)
            or metrics.get("weights_sha256")
            != model_policy["weights_sha256"]
            or metrics.get("external_manifest_sha256")
            != _sha256(manifest_path)
            or metrics.get("official_hm3d_test_set_used") is not False
            or metrics.get("navigation_used") is not False
        ):
            raise ValueError(
                f"External blind sequence/provenance mismatch: {metrics_path}"
            )
        for record in records:
            for metric in LOWER_METRICS + HIGHER_METRICS:
                float(record[metric])
        results[dataset] = {
            "metrics_path": str(metrics_path.resolve()),
            "metrics_sha256": _sha256(metrics_path),
            "records": records,
        }
    return results, {
        "run_config": str(run_config_path.resolve()),
        "run_config_sha256": _sha256(run_config_path),
        "completed": str(completed_path.resolve()),
        "completed_sha256": _sha256(completed_path),
        "weights": str(weights.resolve()),
        "weights_sha256": _sha256(weights),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--candidate-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    policy = _load(args.policy)
    manifest = _load(args.manifest)
    expected_total = sum(
        len(dataset["sequences"])
        for dataset in manifest.get("datasets", {}).values()
    )
    if (
        policy.get("status")
        != "predeclared_before_external_evaluator_changes_or_first_model_evaluation"
        or policy.get("external_manifest_sha256")
        != _sha256(args.manifest)
        or policy.get("official_hm3d_test_set_used") is not False
        or policy.get("navigation_allowed") is not False
        or manifest.get("status")
        != "frozen_before_first_nav3r_evaluation"
        or manifest.get("total_sequence_count") != expected_total
        or policy.get("fixed_evaluation", {}).get("sequence_count")
        != expected_total
        or manifest.get("prior_nav3r_result_files_found") != 0
    ):
        raise ValueError("Phase3aq policy or external manifest changed")

    baseline, baseline_artifacts = _verify_run(
        args.baseline_root,
        model_policy=policy["models"]["same_policy_phase1_baseline"],
        manifest=manifest,
        manifest_path=args.manifest,
    )
    candidate, candidate_artifacts = _verify_run(
        args.candidate_root,
        model_policy=policy["models"]["phase3am_candidate"],
        manifest=manifest,
        manifest_path=args.manifest,
    )

    acceptance = policy["acceptance"]
    dataset_records = {}
    all_baseline: list[dict[str, Any]] = []
    all_candidate: list[dict[str, Any]] = []
    for dataset in DATASETS:
        baseline_by_scene = {
            record["scene_id"]: record
            for record in baseline[dataset]["records"]
        }
        candidate_by_scene = {
            record["scene_id"]: record
            for record in candidate[dataset]["records"]
        }
        paired = [
            {
                "scene_id": scene_id,
                "baseline": baseline_by_scene[scene_id],
                "candidate": candidate_by_scene[scene_id],
            }
            for scene_id in sorted(baseline_by_scene)
        ]
        all_baseline.extend(item["baseline"] for item in paired)
        all_candidate.extend(item["candidate"] for item in paired)
        ratios = {
            metric: (
                statistics.fmean(
                    item["candidate"][metric] for item in paired
                )
                / statistics.fmean(
                    item["baseline"][metric] for item in paired
                )
            )
            for metric in LOWER_METRICS + HIGHER_METRICS
        }
        gates = {
            "raw_acc": ratios["raw_acc"]
            <= float(
                acceptance["raw_accuracy_candidate_over_baseline_max"]
            ),
            "raw_comp": ratios["raw_comp"]
            <= float(
                acceptance["raw_completeness_candidate_over_baseline_max"]
            ),
            "metric_acc": ratios["metric_acc"]
            <= float(
                acceptance["metric_accuracy_candidate_over_baseline_max"]
            ),
            "metric_comp": ratios["metric_comp"]
            <= float(
                acceptance[
                    "metric_completeness_candidate_over_baseline_max"
                ]
            ),
            "raw_nc": ratios["raw_nc"]
            >= float(acceptance["raw_normal_min_retention"]),
            "metric_nc": ratios["metric_nc"]
            >= float(acceptance["metric_normal_min_retention"]),
        }
        dataset_records[dataset] = {
            "sequence_count": len(paired),
            "candidate_over_baseline_ratios": ratios,
            "gates": gates,
            "passed": all(gates.values()),
            "baseline_metrics": {
                metric: _summary(
                    [item["baseline"][metric] for item in paired]
                )
                for metric in LOWER_METRICS + HIGHER_METRICS
            },
            "candidate_metrics": {
                metric: _summary(
                    [item["candidate"][metric] for item in paired]
                )
                for metric in LOWER_METRICS + HIGHER_METRICS
            },
            "baseline_artifact": {
                key: value
                for key, value in baseline[dataset].items()
                if key != "records"
            },
            "candidate_artifact": {
                key: value
                for key, value in candidate[dataset].items()
                if key != "records"
            },
        }

    expected_total = int(manifest["total_sequence_count"])
    accepted = (
        len(all_baseline) == expected_total
        and len(all_candidate) == expected_total
        and all(record["passed"] for record in dataset_records.values())
    )
    aggregate_ratios = {
        metric: (
            statistics.fmean(record[metric] for record in all_candidate)
            / statistics.fmean(record[metric] for record in all_baseline)
        )
        for metric in LOWER_METRICS + HIGHER_METRICS
    }
    output = {
        "status": "complete_candidate" if accepted else "complete_no_candidate",
        "accepted": accepted,
        "decision": (
            "Phase3am external generalization supported on both datasets."
            if accepted
            else "Phase3am remains the HM3D baseline, but external generalization is not proven."
        ),
        "dataset_results": dataset_records,
        "aggregate_candidate_over_baseline_ratios": aggregate_ratios,
        "aggregate_raw_accuracy_improvement_fraction": (
            1.0 - aggregate_ratios["raw_acc"]
        ),
        "aggregate_raw_completeness_improvement_fraction": (
            1.0 - aggregate_ratios["raw_comp"]
        ),
        "artifacts": {
            "policy": {
                "path": str(args.policy.resolve()),
                "sha256": _sha256(args.policy),
            },
            "manifest": {
                "path": str(args.manifest.resolve()),
                "sha256": _sha256(args.manifest),
            },
            "baseline": baseline_artifacts,
            "candidate": candidate_artifacts,
        },
        "phase3am_weights_changed": False,
        "official_hm3d_test_set_used": False,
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
                "aggregate_raw_accuracy_improvement_fraction": output[
                    "aggregate_raw_accuracy_improvement_fraction"
                ],
                "aggregate_raw_completeness_improvement_fraction": output[
                    "aggregate_raw_completeness_improvement_fraction"
                ],
            }
        )
    )
    return 0 if accepted else 2


if __name__ == "__main__":
    raise SystemExit(main())
