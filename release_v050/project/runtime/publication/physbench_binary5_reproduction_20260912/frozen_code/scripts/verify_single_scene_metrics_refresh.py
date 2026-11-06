from __future__ import annotations

import argparse
import json
from pathlib import Path


OPERATIONAL_KEYS = {"runtime_seconds", "peak_gpu_memory_mb"}


def verify(
    authoritative_path: Path,
    refreshed_path: Path,
    expected_weights: Path,
    scene_id: str,
    *,
    tolerance: float = 0.0,
) -> float:
    expected_weights = expected_weights.resolve()
    payloads = []
    for path in (authoritative_path, refreshed_path):
        config = json.loads(path.with_name("run_config.json").read_text(encoding="utf-8"))
        if Path(config.get("weights", "")).resolve() != expected_weights:
            raise ValueError(f"Metrics weights mismatch: {path}")
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    authoritative, refreshed = payloads
    original = next(
        (item for item in authoritative.get("scenes", []) if item.get("scene_id") == scene_id),
        None,
    )
    if original is None:
        raise ValueError(f"Authoritative metrics do not contain {scene_id}")
    refreshed_scenes = refreshed.get("scenes", [])
    if len(refreshed_scenes) != 1 or refreshed_scenes[0].get("scene_id") != scene_id:
        raise ValueError("Refreshed metrics must contain exactly the requested scene")
    current = refreshed_scenes[0]
    max_difference = 0.0
    for key, value in original.items():
        if key in {"scene_id", *OPERATIONAL_KEYS} or not isinstance(value, (int, float)):
            continue
        if key not in current:
            raise ValueError(f"Refreshed scene is missing authoritative metric {key}")
        max_difference = max(max_difference, abs(float(value) - float(current[key])))
    if max_difference > tolerance:
        raise ValueError(
            f"Single-scene scientific metrics changed: {max_difference} > {tolerance}"
        )
    refreshed_config = json.loads(
        refreshed_path.with_name("run_config.json").read_text(encoding="utf-8")
    )
    if refreshed_config.get("geometry_camera_policy") != "predicted":
        raise ValueError("Default refresh did not preserve predicted camera policy")
    if refreshed.get("geometry_camera_source") != "predicted":
        raise ValueError("Default refresh metrics did not record predicted camera source")
    return max_difference


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--authoritative", type=Path, required=True)
    parser.add_argument("--refreshed", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--scene-id", required=True)
    parser.add_argument("--tolerance", type=float, default=0.0)
    args = parser.parse_args()
    difference = verify(
        args.authoritative,
        args.refreshed,
        args.weights,
        args.scene_id,
        tolerance=args.tolerance,
    )
    print(json.dumps({"max_scientific_absolute_difference": difference}))


if __name__ == "__main__":
    main()
