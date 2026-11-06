from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRIC_KEYS = ("raw_acc", "raw_comp", "raw_nc", "acc", "comp", "nc")


def _named_path(value: str) -> tuple[str, Path]:
    name, separator, raw_path = value.partition("=")
    if not separator or not name.strip() or not raw_path.strip():
        raise argparse.ArgumentTypeError("Expected NAME=PATH")
    return name.strip(), Path(raw_path)


def _read_manifest(path: Path) -> list[str]:
    scenes = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    scenes = [scene for scene in scenes if scene and not scene.startswith("#")]
    if len(scenes) != len(set(scenes)):
        raise ValueError(f"Duplicate scene names in manifest: {path}")
    if not scenes:
        raise ValueError(f"Empty scene manifest: {path}")
    return scenes


def load_validation_result(
    metrics_path: Path, expected_scenes: list[str]
) -> dict[str, Any]:
    """Load one reconstruction result and reject test-set or partial runs."""
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    run_config_path = metrics_path.with_name("run_config.json")
    run_config = json.loads(run_config_path.read_text(encoding="utf-8"))

    if run_config.get("split") != "train":
        raise ValueError(
            f"Model selection accepts only split=train, got {run_config.get('split')!r} "
            f"in {run_config_path}"
        )
    result_scenes = [item["scene_id"] for item in metrics.get("scenes", [])]
    if len(result_scenes) != len(set(result_scenes)):
        raise ValueError(f"Duplicate evaluated scenes in {metrics_path}")
    if set(result_scenes) != set(expected_scenes):
        missing = sorted(set(expected_scenes) - set(result_scenes))
        extra = sorted(set(result_scenes) - set(expected_scenes))
        raise ValueError(
            f"Validation scene mismatch in {metrics_path}; missing={missing}, extra={extra}"
        )

    mean = metrics.get("mean", {})
    missing_metrics = [key for key in METRIC_KEYS if key not in mean]
    if missing_metrics:
        raise ValueError(f"Missing mean metrics {missing_metrics} in {metrics_path}")
    return {
        "metrics_path": str(metrics_path),
        "scene_count": len(result_scenes),
        "mean": {key: float(mean[key]) for key in METRIC_KEYS},
    }


def select_candidate(
    baseline: tuple[str, dict[str, Any]],
    candidates: list[tuple[str, dict[str, Any]]],
    *,
    accuracy_tolerance: float,
) -> tuple[str, list[dict[str, Any]]]:
    """Select lowest completeness while bounding raw-accuracy regression."""
    if accuracy_tolerance < 0:
        raise ValueError("accuracy_tolerance must be non-negative")
    baseline_name, baseline_result = baseline
    baseline_mean = baseline_result["mean"]
    max_raw_acc = baseline_mean["raw_acc"] * (1.0 + accuracy_tolerance)
    records: list[dict[str, Any]] = []
    eligible: list[tuple[str, dict[str, Any]]] = []
    for name, result in candidates:
        mean = result["mean"]
        passed = mean["raw_acc"] <= max_raw_acc
        record = {
            "name": name,
            **result,
            "eligible": passed,
            "delta_vs_baseline": {
                key: mean[key] - baseline_mean[key] for key in METRIC_KEYS
            },
        }
        records.append(record)
        if passed:
            eligible.append((name, result))
    if not eligible:
        raise ValueError(
            f"No candidate is within the raw-accuracy tolerance of baseline {baseline_name!r}"
        )
    selected_name, _ = min(
        eligible,
        key=lambda item: (
            item[1]["mean"]["raw_comp"],
            -item[1]["mean"]["raw_nc"],
            item[1]["mean"]["raw_acc"],
            item[0],
        ),
    )
    return selected_name, records


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select a reconstruction candidate on the fixed HM3D validation scenes. "
            "Lower raw completeness wins after enforcing an accuracy-regression bound."
        )
    )
    parser.add_argument("--scene-manifest", type=Path, required=True)
    parser.add_argument("--baseline", type=_named_path, required=True)
    parser.add_argument(
        "--candidate", type=_named_path, action="append", required=True
    )
    parser.add_argument("--accuracy-tolerance", type=float, default=0.005)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    expected_scenes = _read_manifest(args.scene_manifest)
    baseline_name, baseline_path = args.baseline
    baseline_result = load_validation_result(baseline_path, expected_scenes)
    candidate_results = [
        (name, load_validation_result(path, expected_scenes))
        for name, path in args.candidate
    ]
    selected_name, records = select_candidate(
        (baseline_name, baseline_result),
        candidate_results,
        accuracy_tolerance=args.accuracy_tolerance,
    )
    output = {
        "selection_split": "HM3D scans_train held-out validation scenes",
        "scene_manifest": str(args.scene_manifest),
        "scene_count": len(expected_scenes),
        "policy": {
            "primary": "minimize raw_comp",
            "constraint": "raw_acc <= baseline * (1 + accuracy_tolerance)",
            "accuracy_tolerance": args.accuracy_tolerance,
            "tie_breakers": ["maximize raw_nc", "minimize raw_acc", "name"],
        },
        "baseline": {"name": baseline_name, **baseline_result},
        "candidates": records,
        "selected": selected_name,
        "test_set_used_for_selection": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
