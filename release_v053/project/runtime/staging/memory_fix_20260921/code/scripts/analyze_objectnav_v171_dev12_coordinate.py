#!/usr/bin/env python3
"""Compare v171 correct geometry with a PTv3-pre-axis-scramble control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = (
    "success_010m", "success_025m", "spl_010m", "spl_025m",
    "soft_spl", "final_dtg_m", "collision_per_action_rate",
)


def read_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    files = sorted(path.rglob("records_*.jsonl"))
    rows = [
        json.loads(line)
        for file in files
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, got {len(rows)}")
    return rows


def summary(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(float(row[name]) for row in rows) for name in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correct-root", type=Path, required=True)
    parser.add_argument("--coordinate-root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if prereg.get("schema") != (
        "nav3r-objectnav-v171-dev12-coordinate-preregistration/v1"
    ) or prereg.get("created_before_coordinate_outcomes") is not True:
        raise RuntimeError("invalid v171 coordinate preregistration")
    expected = 12
    seed = int(prereg["selected_seed"])
    correct_rows = read_rows(args.correct_root / f"seed{seed}_correct", expected)
    coordinate_rows = read_rows(args.coordinate_root / "coordinate", expected)
    correct = {str(row["identity_sha256"]): row for row in correct_rows}
    coordinate = {str(row["identity_sha256"]): row for row in coordinate_rows}
    if set(correct) != set(coordinate) or len(correct) != expected:
        raise RuntimeError("correct/coordinate identities do not pair")
    changed_fractions = []
    grid_fractions = []
    active = 0
    exact_decision = 0
    for row in coordinate_rows:
        if row.get("status") != "complete":
            raise RuntimeError("coordinate episode incomplete")
        if row.get("candidate_local_control_mode") != "pre_ptv3_axis_scramble":
            raise RuntimeError("coordinate control mode drifted")
        video = Path(row["video"])
        if not video.is_file() or video.stat().st_size <= 1000:
            raise RuntimeError(f"missing coordinate video: {video}")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            if details.get("nav3r_point_branch_active") is not True:
                continue
            active += 1
            exact_decision += int(
                float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
            )
            control = details.get("pre_ptv3_coordinate_control") or {}
            if not (
                control.get("schema") == "nav3r-pre-ptv3-coordinate-control/v156"
                and control.get("mode") == "pre_ptv3_axis_scramble"
                and control.get("input_feature_tensor_exact") is True
                and control.get("batch_tensor_exact") is True
                and control.get("ptv3_reencoded_after_intervention") is True
                and control.get("navigation_outcomes_used") is False
            ):
                raise RuntimeError("pre-PTv3 coordinate control audit failed")
            changed_fractions.append(float(control["coordinate_changed_fraction"]))
            grid_fractions.append(float(control["grid_coordinate_changed_fraction"]))
    if active < 1 or exact_decision != active:
        raise RuntimeError("coordinate point activation/decision exactness failed")
    if min(changed_fractions) < 0.99 or min(grid_fractions) < 0.99:
        raise RuntimeError("coordinate scramble changed fewer than 99% of points")
    metrics = {
        "correct": summary(correct_rows),
        "coordinate": summary(coordinate_rows),
    }
    delta = {
        name: metrics["correct"][name] - metrics["coordinate"][name]
        for name in METRICS
    }
    output = {
        "schema": "nav3r-objectnav-v171-dev12-coordinate-analysis/v1",
        "status": "passed",
        "episode_count": expected,
        "selected_seed": seed,
        "coordinate_video_count": expected,
        "coordinate_active_point_decision_count": active,
        "coordinate_decision_exact_baseline_count": exact_decision,
        "coordinate_changed_fraction_min": min(changed_fractions),
        "grid_coordinate_changed_fraction_min": min(grid_fractions),
        "correct": metrics["correct"],
        "coordinate": metrics["coordinate"],
        "correct_minus_coordinate": delta,
        "geometry_specificity_direction": {
            "definition": (
                "correct beats coordinate on SR@0.25 or SPL@0.25, or on both "
                "SoftSPL and final DTG direction"
            ),
            "passed": bool(
                delta["success_025m"] > 0.0
                or delta["spl_025m"] > 0.0
                or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
            ),
        },
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
