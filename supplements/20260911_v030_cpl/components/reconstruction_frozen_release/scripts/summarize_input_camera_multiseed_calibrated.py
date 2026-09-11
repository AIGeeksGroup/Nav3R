from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.select_input_camera_local_confidence import (
    CLEAN_GEOMETRY_NUMERICAL_LIMITS,
)
from scripts.summarize_input_camera_multiseed import (
    DISTANCE_METRICS,
    GEOMETRY_TRAJECTORY_LIMITS,
    NORMAL_METRICS,
    _incremental_gate,
    _load,
    _sha256,
    _system_gate,
)


def _calibrated_system_gate(
    baseline: dict[str, float],
    candidate: dict[str, float],
    clean_geometry_reference: dict[str, float],
) -> dict[str, Any]:
    gate = _system_gate(baseline, candidate)
    gate["precalibration_strict_geometry_gate"] = gate["geometry_pose_gate"]
    limits = {
        key: max(
            CLEAN_GEOMETRY_NUMERICAL_LIMITS[key],
            clean_geometry_reference[key] * 1.05 + 1e-8,
        )
        for key in GEOMETRY_TRAJECTORY_LIMITS
    }
    geometry_pose_gate = all(candidate[key] <= limits[key] for key in limits)
    improvement = gate["relative_improvement"]
    gate["geometry_pose_gate"] = geometry_pose_gate
    gate["geometry_pose_limits"] = limits
    gate["passed"] = (
        improvement["raw_acc"] >= -0.005
        and improvement["raw_comp"] >= -0.005
        and improvement["raw_nc"] >= -0.01
        and max(improvement["raw_acc"], improvement["raw_comp"]) >= 0.02
        and improvement["metric_acc"] >= -0.005
        and improvement["metric_comp"] >= -0.005
        and improvement["metric_nc"] >= -0.01
        and all(ratio <= 1.05 for ratio in gate["depth_ratios"].values())
        and gate["depth_average_ratio"] <= 1.0
        and geometry_pose_gate
    )
    return gate


def summarize_calibrated(
    baseline: dict[str, float],
    same_policy_phase1: dict[str, float],
    seeds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    if set(seeds) != {"42", "123", "777"}:
        raise ValueError("Exactly training seeds 42, 123, and 777 are required")
    seed_records: dict[str, Any] = {}
    for seed, metrics in sorted(seeds.items(), key=lambda item: int(item[0])):
        seed_records[seed] = {
            "system_gate": _calibrated_system_gate(
                baseline, metrics, same_policy_phase1
            ),
            "same_policy_incremental_gate": _incremental_gate(
                same_policy_phase1, metrics
            ),
        }
    aggregate = {
        key: statistics.fmean(float(metrics[key]) for metrics in seeds.values())
        for key in (*DISTANCE_METRICS, *NORMAL_METRICS)
    }
    aggregate_raw_improvement = {
        key: (same_policy_phase1[key] - aggregate[key])
        / max(abs(same_policy_phase1[key]), 1e-12)
        for key in ("raw_acc", "raw_comp")
    }
    aggregate_incremental_gate = max(aggregate_raw_improvement.values()) >= 0.005
    phase1_system_gate = _calibrated_system_gate(
        baseline, same_policy_phase1, same_policy_phase1
    )
    all_seeds_eligible = (
        all(record["system_gate"]["passed"] for record in seed_records.values())
        and all(
            record["same_policy_incremental_gate"]["passed"]
            for record in seed_records.values()
        )
        and aggregate_incremental_gate
    )
    return {
        "status": "complete",
        "phase1_same_policy_system_gate": phase1_system_gate,
        "seeds": seed_records,
        "aggregate_seed_metrics": aggregate,
        "aggregate_raw_improvement_vs_same_policy_phase1": aggregate_raw_improvement,
        "aggregate_incremental_improvement_at_least_0_5_percent": aggregate_incremental_gate,
        "all_seeds_eligible": all_seeds_eligible,
        "required_seeds": [42, 123, 777],
        "official_test_set_used": False,
        "geometry_numerical_calibration": {
            "reason": "Clean input poses have a measured float32 inversion/decomposition floor.",
            "fixed_minimum_limits": CLEAN_GEOMETRY_NUMERICAL_LIMITS,
            "same_policy_phase1_reference": {
                key: same_policy_phase1[key] for key in GEOMETRY_TRAJECTORY_LIMITS
            },
            "legacy_camera_head_trajectory_is_diagnostic_only": True,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument(
        "--camera-policy",
        choices=("input_extrinsics", "input_both"),
        required=True,
    )
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--same-policy-phase1", type=Path, required=True)
    parser.add_argument("--seed", action="append", required=True)
    parser.add_argument("--source-report", type=Path, required=True)
    parser.add_argument("--scope", default="summary_only_no_gpu_rerun")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    expected_scenes = [
        line.strip()
        for line in args.scene_manifest.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.startswith("#")
    ]
    seed_paths: dict[str, Path] = {}
    for item in args.seed:
        seed, separator, raw_path = item.partition("=")
        if not separator or seed in seed_paths:
            raise ValueError("Each --seed must be a unique SEED=PATH")
        seed_paths[seed] = Path(raw_path)
    source = json.loads(args.source_report.read_text(encoding="utf-8"))
    if source.get("status") != "complete" or source.get("official_test_set_used") is not False:
        raise ValueError("Recovery requires a complete validation-only source report")

    baseline, baseline_provenance = _load(args.baseline, expected_scenes, None)
    phase1, phase1_provenance = _load(
        args.same_policy_phase1, expected_scenes, args.camera_policy
    )
    seeds: dict[str, dict[str, float]] = {}
    seed_provenance: dict[str, Any] = {}
    for seed, path in seed_paths.items():
        seeds[seed], seed_provenance[seed] = _load(
            path, expected_scenes, args.camera_policy
        )
    weight_hashes = {
        record.get("weights_sha256") for record in seed_provenance.values()
    }
    if len(weight_hashes) != 3 or None in weight_hashes:
        raise ValueError("Every training seed must use a distinct hashed weights artifact")

    report = summarize_calibrated(baseline, phase1, seeds)
    report.update(
        camera_policy=args.camera_policy,
        scene_manifest=str(args.scene_manifest),
        baseline_provenance=baseline_provenance,
        same_policy_phase1_provenance=phase1_provenance,
        seed_artifact_provenance=seed_provenance,
        source_report=str(args.source_report),
        source_report_sha256=_sha256(args.source_report),
        recovery_scope=args.scope,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return 0 if report["all_seeds_eligible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
