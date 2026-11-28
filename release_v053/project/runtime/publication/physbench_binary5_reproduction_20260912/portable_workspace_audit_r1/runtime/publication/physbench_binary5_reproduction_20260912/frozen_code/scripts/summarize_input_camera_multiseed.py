from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any


DISTANCE_METRICS = ("raw_acc", "raw_comp", "metric_acc", "metric_comp")
NORMAL_METRICS = ("raw_nc", "metric_nc")
DEPTH_METRICS = ("depth_scale_consistency", "depth_global_log_scale_error")
GEOMETRY_TRAJECTORY_LIMITS = {
    "geometry_trajectory_ate_sim3": 1e-5,
    "geometry_trajectory_rpe_translation": 1e-5,
    "geometry_trajectory_rpe_rotation_deg": 1e-3,
    "geometry_trajectory_log_scale_drift": 1e-5,
    "geometry_trajectory_global_log_scale_error": 1e-5,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _improvement(reference: float, candidate: float, *, higher: bool = False) -> float:
    denominator = max(abs(reference), 1e-12)
    return (
        (candidate - reference) / denominator
        if higher
        else (reference - candidate) / denominator
    )


def _system_gate(baseline: dict[str, float], candidate: dict[str, float]) -> dict[str, Any]:
    improvement = {
        key: _improvement(baseline[key], candidate[key])
        for key in DISTANCE_METRICS
    }
    improvement.update(
        {
            key: _improvement(baseline[key], candidate[key], higher=True)
            for key in NORMAL_METRICS
        }
    )
    depth_ratios = {
        key: candidate[key] / max(baseline[key], 1e-12) for key in DEPTH_METRICS
    }
    geometry_pose_gate = all(
        candidate[key] <= limit
        for key, limit in GEOMETRY_TRAJECTORY_LIMITS.items()
    )
    passed = (
        improvement["raw_acc"] >= -0.005
        and improvement["raw_comp"] >= -0.005
        and improvement["raw_nc"] >= -0.01
        and max(improvement["raw_acc"], improvement["raw_comp"]) >= 0.02
        and improvement["metric_acc"] >= -0.005
        and improvement["metric_comp"] >= -0.005
        and improvement["metric_nc"] >= -0.01
        and all(ratio <= 1.05 for ratio in depth_ratios.values())
        and statistics.fmean(depth_ratios.values()) <= 1.0
        and geometry_pose_gate
    )
    return {
        "passed": passed,
        "relative_improvement": improvement,
        "depth_ratios": depth_ratios,
        "depth_average_ratio": statistics.fmean(depth_ratios.values()),
        "geometry_pose_gate": geometry_pose_gate,
        "geometry_trajectory": {
            key: candidate[key] for key in GEOMETRY_TRAJECTORY_LIMITS
        },
    }


def _incremental_gate(reference: dict[str, float], candidate: dict[str, float]) -> dict[str, Any]:
    improvement = {
        key: _improvement(reference[key], candidate[key])
        for key in DISTANCE_METRICS
    }
    improvement.update(
        {
            key: _improvement(reference[key], candidate[key], higher=True)
            for key in NORMAL_METRICS
        }
    )
    passed = (
        improvement["raw_acc"] >= -0.005
        and improvement["raw_comp"] >= -0.005
        and improvement["raw_nc"] >= -0.01
        and improvement["metric_acc"] >= -0.005
        and improvement["metric_comp"] >= -0.005
        and improvement["metric_nc"] >= -0.01
    )
    return {"passed": passed, "relative_improvement": improvement}


def summarize(
    baseline: dict[str, float],
    same_policy_phase1: dict[str, float],
    seeds: dict[str, dict[str, float]],
) -> dict[str, Any]:
    if set(seeds) != {"42", "123", "777"}:
        raise ValueError("Exactly training seeds 42, 123, and 777 are required")
    seed_records: dict[str, Any] = {}
    for seed, metrics in sorted(seeds.items(), key=lambda item: int(item[0])):
        seed_records[seed] = {
            "system_gate": _system_gate(baseline, metrics),
            "same_policy_incremental_gate": _incremental_gate(
                same_policy_phase1, metrics
            ),
        }
    aggregate = {
        key: statistics.fmean(float(metrics[key]) for metrics in seeds.values())
        for key in (*DISTANCE_METRICS, *NORMAL_METRICS)
    }
    aggregate_raw_improvement = {
        key: _improvement(same_policy_phase1[key], aggregate[key])
        for key in ("raw_acc", "raw_comp")
    }
    aggregate_incremental_gate = max(aggregate_raw_improvement.values()) >= 0.005
    phase1_system_gate = _system_gate(baseline, same_policy_phase1)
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
    }


def _load(path: Path, expected_scenes: list[str], expected_policy: str | None) -> tuple[dict[str, float], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config_path = path.with_name("run_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    scenes = [item["scene_id"] for item in payload.get("scenes", [])]
    if scenes != expected_scenes:
        raise ValueError(f"Scene order mismatch: {path}")
    if config.get("split") != "train":
        raise ValueError(f"Only held-out train-split validation is accepted: {path}")
    if expected_policy is not None:
        if config.get("geometry_camera_policy") != expected_policy:
            raise ValueError(f"Camera policy mismatch: {path}")
        if payload.get("geometry_camera_source") != expected_policy:
            raise ValueError(f"Metric camera source mismatch: {path}")
        if config.get("pose_residual_bank") is not None:
            raise ValueError("Clean global selection cannot use a pose residual bank")
        if float(config.get("pose_noise_translation_std", 0.0)) != 0.0:
            raise ValueError("Clean global selection cannot use translation noise")
        if float(config.get("pose_noise_rotation_deg_std", 0.0)) != 0.0:
            raise ValueError("Clean global selection cannot use rotation noise")
    mean = payload.get("mean", {})
    required = set(DISTANCE_METRICS + NORMAL_METRICS + DEPTH_METRICS) | set(
        GEOMETRY_TRAJECTORY_LIMITS
    )
    # Historical baseline metrics predate the geometry-trajectory fields.
    if expected_policy is None:
        required -= set(GEOMETRY_TRAJECTORY_LIMITS)
    missing = sorted(required - set(mean))
    if missing:
        raise ValueError(f"Missing metrics {missing}: {path}")
    provenance = {
        "metrics_path": str(path),
        "metrics_sha256": _sha256(path),
        "run_config_path": str(config_path),
        "run_config_sha256": _sha256(config_path),
    }
    weights = config.get("weights")
    if weights:
        weights_path = Path(weights).resolve()
        if not weights_path.is_file():
            raise ValueError(f"Missing recorded weights: {weights_path}")
        provenance.update(
            weights_path=str(weights_path),
            weights_sha256=_sha256(weights_path),
        )
    return {key: float(value) for key, value in mean.items()}, provenance


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--camera-policy", choices=("input_extrinsics", "input_both"), required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--same-policy-phase1", type=Path, required=True)
    parser.add_argument("--seed", action="append", required=True)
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
    weights = {
        record.get("weights_sha256") for record in seed_provenance.values()
    }
    if len(weights) != 3 or None in weights:
        raise ValueError("Every training seed must use a distinct hashed weights artifact")
    report = summarize(baseline, phase1, seeds)
    report.update(
        camera_policy=args.camera_policy,
        scene_manifest=str(args.scene_manifest),
        baseline_provenance=baseline_provenance,
        same_policy_phase1_provenance=phase1_provenance,
        seed_artifact_provenance=seed_provenance,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    if not report["all_seeds_eligible"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
