#!/usr/bin/env python3
"""Audit a paired v77/v80 external-causal comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


METRICS = (
    "mean_loss",
    "ground_accuracy",
    "global_any_positive_ground_accuracy",
    "decision_accuracy",
    "joint_accuracy",
)


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v77-report", type=Path, required=True)
    parser.add_argument("--v80-report", type=Path, required=True)
    parser.add_argument("--v77-phase1-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    v77 = read(args.v77_report)
    v80 = read(args.v80_report)
    phase1 = read(args.v77_phase1_report)
    for name, report in (("v77", v77), ("v80", v80)):
        if report.get("teacher_label_sha256") != phase1.get(
            "teacher_label_sha256"
        ):
            raise RuntimeError(f"{name}/phase1 teacher label SHA drift")
        if report.get("split_protocol") != phase1.get("split_protocol"):
            raise RuntimeError(f"{name}/phase1 split protocol drift")
        if report.get("external_scenes") != phase1.get("external_scenes"):
            raise RuntimeError(f"{name}/phase1 external scene drift")
        if report.get("final_causal_evaluation") is None:
            raise RuntimeError(f"{name} lacks a final causal panel")
    if v77.get("history") != phase1.get("history"):
        raise RuntimeError("v77 causal rerun did not exactly reproduce phase1")

    first = v77["final_causal_evaluation"]
    second = v80["final_causal_evaluation"]
    if first["record_count"] != second["record_count"]:
        raise RuntimeError("v77/v80 external record counts differ")
    if first["conditions"]["baseline"] != second["conditions"]["baseline"]:
        raise RuntimeError("v77/v80 frozen baselines differ")
    if set(first["conditions"]) != set(second["conditions"]):
        raise RuntimeError("v77/v80 causal conditions differ")

    conditions = {}
    for condition in first["conditions"]:
        left = first["conditions"][condition]
        right = second["conditions"][condition]
        conditions[condition] = {
            "v77": {metric: float(left[metric]) for metric in METRICS},
            "v80": {metric: float(right[metric]) for metric in METRICS},
            "v80_minus_v77": {
                metric: float(right[metric]) - float(left[metric])
                for metric in METRICS
            },
        }

    output = {
        "schema": "nav3r-objectnav-v77-v80-external-causal-comparison/v98",
        "status": "pass",
        "performance_status": {
            "v77": bool(first["strict_bridge_gate"]["passed"]),
            "v80": bool(second["strict_bridge_gate"]["passed"]),
        },
        "teacher_label_sha256": v77["teacher_label_sha256"],
        "split_protocol": v77["split_protocol"],
        "record_count_per_condition": int(first["record_count"]),
        "phase1_history_exactly_reproduced_by_v77": True,
        "frozen_baseline_exactly_equal_between_v77_v80": True,
        "conditions": conditions,
        "v77_strict_gate": first["strict_bridge_gate"],
        "v80_strict_gate": second["strict_bridge_gate"],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "pass", "output": str(args.output)}))


if __name__ == "__main__":
    main()
