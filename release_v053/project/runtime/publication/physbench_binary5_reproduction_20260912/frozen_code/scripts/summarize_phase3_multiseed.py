from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
from pathlib import Path
from typing import Dict, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.select_phase3_candidate import (
    METRIC_ANCHORED_METRICS,
    METRIC_WEIGHTS,
    load_metrics,
    score_candidates,
)


def _named_path(value: str) -> Tuple[str, Path]:
    name, separator, path = value.partition("=")
    if not separator or not name or not path:
        raise argparse.ArgumentTypeError("Expected SEED=PATH")
    return name, Path(path)


def _read_manifest(path: Path) -> list[str]:
    scenes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return [scene for scene in scenes if scene and not scene.startswith("#")]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_artifact_provenance(metrics_path: Path) -> dict:
    config_path = metrics_path.with_name("run_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    recorded_weights = config.get("weights")
    if not recorded_weights:
        raise ValueError(f"Missing weights provenance: {metrics_path}")
    weights_path = Path(recorded_weights).resolve()
    if not weights_path.is_file():
        raise ValueError(f"Recorded weights do not exist: {weights_path}")
    return {
        "metrics_path": str(metrics_path),
        "metrics_sha256": _sha256(metrics_path),
        "run_config_path": str(config_path),
        "run_config_sha256": _sha256(config_path),
        "weights_path": str(weights_path),
        "weights_sha256": _sha256(weights_path),
    }


def summarize_multiseed(
    baseline: Dict[str, float],
    seeds: Dict[str, Dict[str, float]],
    *,
    raw_tolerance: float = 0.005,
    raw_nc_tolerance: float = 0.01,
    consistency_metric_tolerance: float = 0.05,
    min_raw_improvement: float = 0.02,
    require_metric_anchored: bool = False,
) -> dict:
    if len(seeds) < 3:
        raise ValueError("At least three independent seeds are required")
    _, records = score_candidates(
        baseline,
        seeds,
        raw_tolerance=raw_tolerance,
        raw_nc_tolerance=raw_nc_tolerance,
        consistency_metric_tolerance=consistency_metric_tolerance,
        min_raw_improvement=min_raw_improvement,
        require_metric_anchored=require_metric_anchored,
    )
    metric_names = tuple(METRIC_WEIGHTS) + ("raw_nc",)
    if require_metric_anchored:
        metric_names += METRIC_ANCHORED_METRICS
    aggregate = {}
    for metric in metric_names:
        values = [float(seeds[seed][metric]) for seed in sorted(seeds)]
        aggregate[metric] = {
            "mean": statistics.fmean(values),
            "population_std": statistics.pstdev(values),
            "min": min(values),
            "max": max(values),
        }
    eligible_count = sum(bool(record["eligible"]) for record in records)
    return {
        "seed_count": len(seeds),
        "eligible_seed_count": eligible_count,
        "all_seeds_eligible": eligible_count == len(seeds),
        "seeds": records,
        "aggregate": aggregate,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Require a phase-3 reconstruction configuration to pass on every seed."
    )
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--seed", type=_named_path, action="append", required=True)
    parser.add_argument("--required-seed", action="append", default=[])
    parser.add_argument("--raw-tolerance", type=float, default=0.005)
    parser.add_argument("--raw-nc-tolerance", type=float, default=0.01)
    parser.add_argument("--consistency-metric-tolerance", type=float, default=0.05)
    parser.add_argument("--min-raw-improvement", type=float, default=0.02)
    parser.add_argument("--require-metric-anchored", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    scenes = _read_manifest(args.scene_manifest)
    baseline = load_metrics(args.baseline, scenes)
    seed_paths = dict(args.seed)
    if len(seed_paths) != len(args.seed):
        raise ValueError("Seed names must be unique")
    required_seeds = set(args.required_seed)
    if required_seeds and set(seed_paths) != required_seeds:
        raise ValueError(
            f"Seed set must be {sorted(required_seeds)}, got {sorted(seed_paths)}"
        )
    seed_provenance = {
        name: seed_artifact_provenance(path) for name, path in seed_paths.items()
    }
    resolved_weight_paths = {
        item["weights_path"] for item in seed_provenance.values()
    }
    if len(resolved_weight_paths) != len(seed_paths):
        raise ValueError("Every seed must resolve to a distinct weights artifact")
    seeds = {name: load_metrics(path, scenes) for name, path in seed_paths.items()}
    result = summarize_multiseed(
        baseline,
        seeds,
        raw_tolerance=args.raw_tolerance,
        raw_nc_tolerance=args.raw_nc_tolerance,
        consistency_metric_tolerance=args.consistency_metric_tolerance,
        min_raw_improvement=args.min_raw_improvement,
        require_metric_anchored=args.require_metric_anchored,
    )
    result.update(
        {
            "selection_split": "HM3D scans_train held-out validation scenes",
            "scene_manifest": str(args.scene_manifest),
            "baseline_metrics": str(args.baseline),
            "seed_metric_paths": {name: str(path) for name, path in seed_paths.items()},
            "required_seeds": sorted(required_seeds),
            "seed_artifact_provenance": seed_provenance,
            "unique_weight_artifact_count": len(resolved_weight_paths),
            "test_set_used_for_selection": False,
            "require_metric_anchored": args.require_metric_anchored,
        }
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"all_seeds_eligible": result["all_seeds_eligible"]}))
    if not result["all_seeds_eligible"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
