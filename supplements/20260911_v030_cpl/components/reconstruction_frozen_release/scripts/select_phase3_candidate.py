from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple


METRIC_WEIGHTS = {
    "raw_acc": 0.18,
    "raw_comp": 0.18,
    "trajectory_ate_sim3": 0.10,
    "trajectory_rpe_translation": 0.10,
    "trajectory_rpe_rotation_deg": 0.07,
    "trajectory_log_scale_drift": 0.10,
    "trajectory_global_log_scale_error": 0.08,
    "depth_scale_consistency": 0.10,
    "depth_global_log_scale_error": 0.09,
}
CONSISTENCY_METRICS = (
    "trajectory_ate_sim3",
    "trajectory_rpe_translation",
    "trajectory_rpe_rotation_deg",
    "trajectory_log_scale_drift",
    "trajectory_global_log_scale_error",
    "depth_scale_consistency",
    "depth_global_log_scale_error",
)
METRIC_ANCHORED_METRICS = ("metric_acc", "metric_comp", "metric_nc")


def _named_path(value: str) -> Tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    return name, Path(path)


def _read_manifest(path: Path) -> list[str]:
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_metrics(path: Path, expected_scenes: list[str]) -> Dict[str, float]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    config = json.loads(path.with_name("run_config.json").read_text(encoding="utf-8"))
    if config.get("split") != "train":
        raise ValueError(f"Phase-3 selection only accepts split=train: {path}")
    scenes = [item["scene_id"] for item in payload.get("scenes", [])]
    if scenes != expected_scenes and set(scenes) != set(expected_scenes):
        raise ValueError(f"Validation scene mismatch: {path}")
    mean = payload.get("mean", {})
    missing = sorted((set(METRIC_WEIGHTS) | {"raw_nc"}) - set(mean))
    if missing:
        raise ValueError(f"Missing metrics {missing}: {path}")
    keys = set(METRIC_WEIGHTS) | {"raw_nc"}
    keys.update(key for key in METRIC_ANCHORED_METRICS if key in mean)
    return {key: float(mean[key]) for key in keys}


def score_candidates(
    baseline: Dict[str, float],
    candidates: Dict[str, Dict[str, float]],
    *,
    raw_tolerance: float,
    raw_nc_tolerance: float = 0.01,
    consistency_metric_tolerance: float = 0.05,
    min_raw_improvement: float = 0.02,
    require_metric_anchored: bool = False,
    metric_raw_tolerance: float = 0.005,
    metric_nc_tolerance: float = 0.01,
) -> Tuple[str | None, list[dict]]:
    if require_metric_anchored:
        missing_baseline = sorted(set(METRIC_ANCHORED_METRICS) - set(baseline))
        if missing_baseline:
            raise ValueError(
                f"Baseline is missing metric-anchored fields: {missing_baseline}"
            )
    records = []
    eligible_records = []
    for name, metrics in sorted(candidates.items()):
        ratios = {
            key: metrics[key] / max(baseline[key], 1e-12) for key in METRIC_WEIGHTS
        }
        consistency_ratio = sum(ratios[key] for key in CONSISTENCY_METRICS) / len(
            CONSISTENCY_METRICS
        )
        raw_nc_ratio = metrics["raw_nc"] / max(baseline["raw_nc"], 1e-12)
        best_raw_improvement = max(
            1.0 - ratios["raw_acc"], 1.0 - ratios["raw_comp"]
        )
        consistency_metric_gate = all(
            ratios[key] <= 1.0 + consistency_metric_tolerance
            for key in CONSISTENCY_METRICS
        )
        metric_anchored_ratios = None
        metric_anchored_gate = True
        if require_metric_anchored:
            missing = sorted(set(METRIC_ANCHORED_METRICS) - set(metrics))
            if missing:
                raise ValueError(
                    f"Candidate {name} is missing metric-anchored fields: {missing}"
                )
            metric_anchored_ratios = {
                key: metrics[key] / max(baseline[key], 1e-12)
                for key in METRIC_ANCHORED_METRICS
            }
            metric_anchored_gate = (
                metric_anchored_ratios["metric_acc"] <= 1.0 + metric_raw_tolerance
                and metric_anchored_ratios["metric_comp"] <= 1.0 + metric_raw_tolerance
                and metric_anchored_ratios["metric_nc"] >= 1.0 - metric_nc_tolerance
            )
        score = sum(METRIC_WEIGHTS[key] * ratios[key] for key in METRIC_WEIGHTS)
        eligible = (
            ratios["raw_acc"] <= 1.0 + raw_tolerance
            and ratios["raw_comp"] <= 1.0 + raw_tolerance
            and raw_nc_ratio >= 1.0 - raw_nc_tolerance
            and best_raw_improvement >= min_raw_improvement
            and consistency_ratio <= 1.0
            and consistency_metric_gate
            and metric_anchored_gate
        )
        record = {
            "name": name,
            "metrics": metrics,
            "ratios_vs_baseline": ratios,
            "consistency_ratio": consistency_ratio,
            "raw_nc_ratio": raw_nc_ratio,
            "best_raw_improvement": best_raw_improvement,
            "consistency_metric_gate": consistency_metric_gate,
            "metric_anchored_ratios": metric_anchored_ratios,
            "metric_anchored_gate": metric_anchored_gate,
            "score": score,
            "eligible": eligible,
        }
        records.append(record)
        if eligible:
            eligible_records.append(record)
    selected = min(eligible_records, key=lambda item: (item["score"], -item["metrics"]["raw_nc"], item["name"])) if eligible_records else None
    return (None if selected is None else str(selected["name"])), records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Leakage-safe phase-3 reconstruction selection.")
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=_named_path, required=True)
    parser.add_argument("--candidate", type=_named_path, action="append", required=True)
    parser.add_argument("--raw-tolerance", type=float, default=0.005)
    parser.add_argument("--raw-nc-tolerance", type=float, default=0.01)
    parser.add_argument("--consistency-metric-tolerance", type=float, default=0.05)
    parser.add_argument("--min-raw-improvement", type=float, default=0.02)
    parser.add_argument("--require-metric-anchored", action="store_true")
    parser.add_argument("--metric-raw-tolerance", type=float, default=0.005)
    parser.add_argument("--metric-nc-tolerance", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenes = _read_manifest(args.scene_manifest)
    baseline_name, baseline_path = args.baseline
    baseline = load_metrics(baseline_path, scenes)
    candidates = {name: load_metrics(path, scenes) for name, path in args.candidate}
    selected, records = score_candidates(
        baseline,
        candidates,
        raw_tolerance=args.raw_tolerance,
        raw_nc_tolerance=args.raw_nc_tolerance,
        consistency_metric_tolerance=args.consistency_metric_tolerance,
        min_raw_improvement=args.min_raw_improvement,
        require_metric_anchored=args.require_metric_anchored,
        metric_raw_tolerance=args.metric_raw_tolerance,
        metric_nc_tolerance=args.metric_nc_tolerance,
    )
    output = {
        "selection_split": "HM3D scans_train held-out validation scenes",
        "scene_manifest": str(args.scene_manifest),
        "baseline": {"name": baseline_name, "metrics": baseline},
        "policy": {
            "metric_weights": METRIC_WEIGHTS,
            "raw_metric_tolerance": args.raw_tolerance,
            "raw_nc_tolerance": args.raw_nc_tolerance,
            "per_consistency_metric_tolerance": args.consistency_metric_tolerance,
            "minimum_raw_accuracy_or_completeness_improvement": args.min_raw_improvement,
            "consistency_must_not_regress_on_average": True,
            "require_metric_anchored": args.require_metric_anchored,
            "metric_raw_tolerance": args.metric_raw_tolerance,
            "metric_nc_tolerance": args.metric_nc_tolerance,
            "test_set_used_for_selection": False,
        },
        "candidates": records,
        "selected": selected,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"selected": selected, "eligible": sum(item["eligible"] for item in records)}))
    if selected is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
