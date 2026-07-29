from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nav3r.navigation.proxy import evaluate_navigation_artifact


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate reconstruction-driven occupancy planning with A*."
    )
    parser.add_argument("--artifact-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resolution", type=float, default=0.20)
    parser.add_argument("--episodes-per-scene", type=int, default=20)
    parser.add_argument("--min-goal-distance", type=float, default=2.0)
    parser.add_argument("--seed", type=int, default=20260721)
    parser.add_argument("--min-success-rate", type=float, default=0.60)
    parser.add_argument("--max-collision-rate", type=float, default=0.10)
    parser.add_argument("--min-spl", type=float, default=0.50)
    parser.add_argument("--min-views-per-second", type=float, default=0.10)
    parser.add_argument("--max-peak-gpu-memory-mb", type=float, default=45000.0)
    parser.add_argument("--fail-on-threshold", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    artifacts = sorted(args.artifact_dir.glob("*.npy"))
    if not artifacts:
        raise FileNotFoundError(f"No reconstruction NPY artifacts in {args.artifact_dir}")
    scene_results = [
        evaluate_navigation_artifact(
            path,
            resolution=args.resolution,
            episodes=args.episodes_per_scene,
            min_goal_distance=args.min_goal_distance,
            seed=args.seed + index,
        )
        for index, path in enumerate(artifacts)
    ]
    weights = np.asarray([item["episodes_evaluated"] for item in scene_results], dtype=float)
    total_weight = max(float(weights.sum()), 1.0)
    mean = {
        key: float(
            sum(float(item[key]) * weight for item, weight in zip(scene_results, weights))
            / total_weight
        )
        for key in (
            "success_rate",
            "collision_rate",
            "spl",
            "free_space_iou",
            "obstacle_precision",
            "obstacle_recall",
        )
    }
    reconstruction_metrics_path = args.artifact_dir / "metrics.json"
    reconstruction_metrics = (
        json.loads(reconstruction_metrics_path.read_text(encoding="utf-8"))
        if reconstruction_metrics_path.exists()
        else {}
    )
    views_per_second = reconstruction_metrics.get("views_per_second")
    peak_gpu_memory_mb = reconstruction_metrics.get("mean", {}).get(
        "peak_gpu_memory_mb"
    )
    resource_passed = (
        views_per_second is not None
        and peak_gpu_memory_mb is not None
        and float(views_per_second) >= args.min_views_per_second
        and float(peak_gpu_memory_mb) <= args.max_peak_gpu_memory_mb
    )
    passed = (
        mean["success_rate"] >= args.min_success_rate
        and mean["collision_rate"] <= args.max_collision_rate
        and mean["spl"] >= args.min_spl
        and resource_passed
    )
    output = {
        "benchmark": "reconstruction_to_occupancy_to_astar_proxy_v1",
        "scope": (
            "Geometric navigation acceptance proxy; not an interactive Habitat "
            "policy evaluation."
        ),
        "thresholds": {
            "min_success_rate": args.min_success_rate,
            "max_collision_rate": args.max_collision_rate,
            "min_spl": args.min_spl,
            "min_views_per_second": args.min_views_per_second,
            "max_peak_gpu_memory_mb": args.max_peak_gpu_memory_mb,
        },
        "resources": {
            "views_per_second": views_per_second,
            "peak_gpu_memory_mb": peak_gpu_memory_mb,
            "passed": resource_passed,
        },
        "mean": mean,
        "passed": passed,
        "scenes": scene_results,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"mean": mean, "passed": passed}, ensure_ascii=False))
    if args.fail_on_threshold and not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
