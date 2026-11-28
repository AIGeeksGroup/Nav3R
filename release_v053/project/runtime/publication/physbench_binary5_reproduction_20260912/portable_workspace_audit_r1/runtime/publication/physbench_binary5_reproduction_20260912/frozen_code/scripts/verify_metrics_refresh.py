from __future__ import annotations

import argparse
import json
from pathlib import Path


OPERATIONAL_KEYS = {"runtime_seconds", "peak_gpu_memory_mb"}


def _weights(metrics_path: Path) -> Path:
    config_path = metrics_path.with_name("run_config.json")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    value = config.get("weights")
    if not value:
        raise ValueError(f"Missing weights provenance: {metrics_path}")
    return Path(value).resolve()


def verify_metrics_refresh(
    authoritative_path: Path,
    refreshed_path: Path,
    expected_weights: Path,
    *,
    tolerance: float = 1e-6,
) -> float:
    expected_weights = expected_weights.resolve()
    for path in (authoritative_path, refreshed_path):
        actual = _weights(path)
        if actual != expected_weights:
            raise ValueError(
                f"Metrics weights mismatch: {path}: {actual} != {expected_weights}"
            )
    authoritative = json.loads(authoritative_path.read_text(encoding="utf-8"))
    refreshed = json.loads(refreshed_path.read_text(encoding="utf-8"))
    first_scenes = {item["scene_id"]: item for item in authoritative["scenes"]}
    second_scenes = {item["scene_id"]: item for item in refreshed["scenes"]}
    if first_scenes.keys() != second_scenes.keys():
        raise ValueError("Refreshed scene set differs from authoritative metrics")

    max_difference = 0.0
    for key, first in authoritative["mean"].items():
        if key in OPERATIONAL_KEYS or not isinstance(first, (int, float)):
            continue
        if key not in refreshed["mean"]:
            raise ValueError(f"Refreshed mean is missing authoritative metric: {key}")
        max_difference = max(
            max_difference, abs(float(first) - float(refreshed["mean"][key]))
        )
    for scene_id, first_scene in first_scenes.items():
        second_scene = second_scenes[scene_id]
        for key, first in first_scene.items():
            if key in {"scene_id", *OPERATIONAL_KEYS} or not isinstance(
                first, (int, float)
            ):
                continue
            if key not in second_scene:
                raise ValueError(
                    f"Refreshed scene {scene_id} is missing authoritative metric: {key}"
                )
            max_difference = max(
                max_difference, abs(float(first) - float(second_scene[key]))
            )
    if max_difference > tolerance:
        raise ValueError(
            f"Refreshed scientific metrics changed: {max_difference} > {tolerance}"
        )
    return max_difference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authoritative", type=Path, required=True)
    parser.add_argument("--refreshed", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--tolerance", type=float, default=1e-6)
    args = parser.parse_args()
    difference = verify_metrics_refresh(
        args.authoritative,
        args.refreshed,
        args.weights,
        tolerance=args.tolerance,
    )
    print(json.dumps({"max_scientific_absolute_difference": difference}))


if __name__ == "__main__":
    main()
