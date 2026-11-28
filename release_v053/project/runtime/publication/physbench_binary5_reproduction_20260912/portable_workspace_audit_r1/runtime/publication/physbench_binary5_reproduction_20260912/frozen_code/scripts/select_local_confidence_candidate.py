from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

from scripts.select_phase3_candidate import (
    CONSISTENCY_METRICS,
    METRIC_ANCHORED_METRICS,
    METRIC_WEIGHTS,
    score_candidates,
)


RELIABILITY_METRICS = (
    "local_gate_confidence_error_correlation",
    "local_gate_high_minus_low_error",
    "local_gate_high_confidence_error",
    "local_gate_count",
)


def _named_path(value: str) -> Tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    return name, Path(path)


def _read_manifest(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def load_full_metrics(
    path: Path,
    expected_scenes: list[str],
    *,
    require_reliability: bool = True,
) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config_path = path.with_name("run_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if config.get("split") != "train":
        raise ValueError(f"Local-confidence selection only accepts split=train: {path}")
    scenes = [item["scene_id"] for item in payload.get("scenes", [])]
    if scenes != expected_scenes and set(scenes) != set(expected_scenes):
        raise ValueError(f"Validation scene mismatch: {path}")
    mean = payload.get("mean", {})
    required = set(METRIC_WEIGHTS) | {"raw_nc"} | set(METRIC_ANCHORED_METRICS)
    if require_reliability:
        required |= set(RELIABILITY_METRICS)
    missing = sorted(required - set(mean))
    if missing:
        raise ValueError(f"Missing metrics {missing}: {path}")
    return {key: float(value) for key, value in mean.items() if isinstance(value, (int, float))}


def verify_metrics_weights(metrics_path: Path, expected_weights: Path) -> None:
    config = json.loads(
        metrics_path.with_name("run_config.json").read_text(encoding="utf-8")
    )
    recorded = config.get("weights")
    if not recorded:
        raise ValueError(f"Missing weights provenance: {metrics_path}")
    if Path(recorded).resolve() != expected_weights.resolve():
        raise ValueError(
            "Metrics weights do not match the declared parent: "
            f"{recorded} vs {expected_weights}"
        )


def score_local_confidence_candidates(
    global_baseline: Dict[str, float],
    parent: Dict[str, float],
    candidates: Dict[str, Dict[str, float]],
    *,
    minimum_correlation_improvement: float = 0.02,
    minimum_gap_improvement: float = 0.005,
    maximum_correlation_regression: float = 0.01,
    maximum_gap_regression: float = 0.002,
    parent_raw_tolerance: float = 0.005,
    parent_nc_tolerance: float = 0.01,
    parent_consistency_average_tolerance: float = 0.005,
) -> Tuple[str | None, list[dict]]:
    """Select a gate that is more reliable without sacrificing reconstruction."""

    _, geometry_records = score_candidates(
        global_baseline,
        candidates,
        raw_tolerance=0.005,
        raw_nc_tolerance=0.01,
        consistency_metric_tolerance=0.05,
        min_raw_improvement=0.02,
        require_metric_anchored=True,
        metric_raw_tolerance=0.005,
        metric_nc_tolerance=0.01,
    )
    geometry_by_name = {item["name"]: item for item in geometry_records}

    records: list[dict] = []
    eligible: list[dict] = []
    for name, metrics in sorted(candidates.items()):
        missing = sorted(set(RELIABILITY_METRICS) - set(metrics))
        if missing:
            raise ValueError(f"Candidate {name} is missing reliability metrics: {missing}")
        parent_missing = sorted(set(RELIABILITY_METRICS) - set(parent))
        if parent_missing:
            raise ValueError(f"Parent is missing reliability metrics: {parent_missing}")

        parent_ratios = {
            key: metrics[key] / max(parent[key], 1e-12)
            for key in METRIC_WEIGHTS
        }
        parent_consistency_ratio = sum(
            parent_ratios[key] for key in CONSISTENCY_METRICS
        ) / len(CONSISTENCY_METRICS)
        parent_raw_nc_ratio = metrics["raw_nc"] / max(parent["raw_nc"], 1e-12)
        parent_metric_ratios = {
            key: metrics[key] / max(parent[key], 1e-12)
            for key in METRIC_ANCHORED_METRICS
        }
        parent_geometry_gate = (
            parent_ratios["raw_acc"] <= 1.0 + parent_raw_tolerance
            and parent_ratios["raw_comp"] <= 1.0 + parent_raw_tolerance
            and parent_raw_nc_ratio >= 1.0 - parent_nc_tolerance
            and all(parent_ratios[key] <= 1.05 for key in CONSISTENCY_METRICS)
            and parent_consistency_ratio <= 1.0 + parent_consistency_average_tolerance
            and parent_metric_ratios["metric_acc"] <= 1.0 + parent_raw_tolerance
            and parent_metric_ratios["metric_comp"] <= 1.0 + parent_raw_tolerance
            and parent_metric_ratios["metric_nc"] >= 1.0 - parent_nc_tolerance
        )

        correlation_improvement = (
            parent["local_gate_confidence_error_correlation"]
            - metrics["local_gate_confidence_error_correlation"]
        )
        gap_improvement = (
            parent["local_gate_high_minus_low_error"]
            - metrics["local_gate_high_minus_low_error"]
        )
        reliability_no_regression = (
            correlation_improvement >= -maximum_correlation_regression
            and gap_improvement >= -maximum_gap_regression
            and metrics["local_gate_high_confidence_error"]
            <= parent["local_gate_high_confidence_error"] * 1.01
            and metrics["local_gate_count"] == parent["local_gate_count"]
        )
        reliability_material_improvement = (
            correlation_improvement >= minimum_correlation_improvement
            or gap_improvement >= minimum_gap_improvement
        )
        geometry_gate = bool(geometry_by_name[name]["eligible"])
        is_eligible = (
            geometry_gate
            and parent_geometry_gate
            and reliability_no_regression
            and reliability_material_improvement
        )
        record = {
            "name": name,
            "geometry_gate_vs_global_baseline": geometry_gate,
            "geometry_gate_vs_parent": parent_geometry_gate,
            "parent_ratios": parent_ratios,
            "parent_consistency_ratio": parent_consistency_ratio,
            "parent_raw_nc_ratio": parent_raw_nc_ratio,
            "parent_metric_ratios": parent_metric_ratios,
            "correlation_improvement": correlation_improvement,
            "gap_improvement": gap_improvement,
            "reliability_no_regression": reliability_no_regression,
            "reliability_material_improvement": reliability_material_improvement,
            "geometry_score": geometry_by_name[name]["score"],
            "metrics": metrics,
            "eligible": is_eligible,
        }
        records.append(record)
        if is_eligible:
            eligible.append(record)

    selected = (
        min(
            eligible,
            key=lambda item: (
                item["metrics"]["local_gate_high_confidence_error"],
                -item["correlation_improvement"],
                item["geometry_score"],
                item["name"],
            ),
        )
        if eligible
        else None
    )
    return (None if selected is None else str(selected["name"])), records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Select a leakage-safe, reliability-improving local confidence gate."
    )
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--global-baseline", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--parent-weights", type=Path, required=True)
    parser.add_argument("--candidate", type=_named_path, action="append", required=True)
    parser.add_argument("--minimum-correlation-improvement", type=float, default=0.02)
    parser.add_argument("--minimum-gap-improvement", type=float, default=0.005)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenes = _read_manifest(args.scene_manifest)
    global_baseline = load_full_metrics(
        args.global_baseline, scenes, require_reliability=False
    )
    parent = load_full_metrics(args.parent, scenes)
    verify_metrics_weights(args.parent, args.parent_weights)
    candidates = {
        name: load_full_metrics(path, scenes) for name, path in args.candidate
    }
    selected, records = score_local_confidence_candidates(
        global_baseline,
        parent,
        candidates,
        minimum_correlation_improvement=args.minimum_correlation_improvement,
        minimum_gap_improvement=args.minimum_gap_improvement,
    )
    output = {
        "selection_split": "HM3D scans_train held-out validation scenes",
        "scene_manifest": str(args.scene_manifest),
        "global_baseline": str(args.global_baseline),
        "parent": str(args.parent),
        "parent_weights": str(args.parent_weights),
        "policy": {
            "minimum_correlation_improvement": args.minimum_correlation_improvement,
            "minimum_gap_improvement": args.minimum_gap_improvement,
            "test_set_used_for_selection": False,
        },
        "candidates": records,
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"selected": selected, "eligible": sum(r["eligible"] for r in records)}))
    if selected is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
