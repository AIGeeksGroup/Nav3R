#!/usr/bin/env python3
"""Audit the preregistered v183 two-scene online safety/direction pilot."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)


def read_rows(path: Path, expected: int) -> list[dict[str, Any]]:
    rows = [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]
    if len(rows) != expected:
        raise RuntimeError(f"{path}: expected {expected} rows, found {len(rows)}")
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, float]:
    return {name: mean(float(row[name]) for row in rows) for name in METRICS}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    prereg = json.loads(args.preregistration.read_text(encoding="utf-8"))
    if not (
        prereg.get("schema")
        == "nav3r-objectnav-v183-two-scene-preregistration/v1"
        and prereg.get("created_before_objectnav_outcomes") is True
        and prereg.get("conditions") == ["baseline", "correct"]
    ):
        raise RuntimeError("invalid v183 two-scene preregistration")
    expected = len(prereg.get("indices") or [])
    if expected != 2:
        raise RuntimeError("v183 pilot requires exactly two episodes")

    baseline_rows = read_rows(args.root / "baseline", expected)
    correct_rows = read_rows(args.root / "correct", expected)
    for label, rows in (("baseline", baseline_rows), ("correct", correct_rows)):
        if any(row.get("status") != "complete" for row in rows):
            raise RuntimeError(f"{label}: incomplete episode")
        for row in rows:
            video = Path(row["video"])
            if not video.is_file() or video.stat().st_size <= 1000:
                raise RuntimeError(f"{label}: missing/truncated video {video}")
    baseline = {str(row["identity_sha256"]): row for row in baseline_rows}
    correct = {str(row["identity_sha256"]): row for row in correct_rows}
    if set(baseline) != set(correct) or len(baseline) != expected:
        raise RuntimeError("v183 baseline/correct episode pairing failed")

    decision_count = 0
    accepted_count = 0
    early_count = 0
    late_object_count = 0
    late_frontier_count = 0
    rejection_reasons = {
        "early_forced_frontier": 0,
        "late_frontier_low_margin": 0,
        "point_decision_prediction_changed": 0,
    }
    quality_gates: list[float] = []
    for row in correct_rows:
        if row.get("point_adapter_kind") != "candidate_local_v182":
            raise RuntimeError("v183 must reuse the frozen v182 early-fusion adapter")
        accepted = row.get("v183_runtime_acceptance") or {}
        if not (
            accepted.get("schema")
            == "nav3r-v183-active-class-safe-runtime-acceptance/v1"
            and accepted.get("first_four_decisions_exact_baseline") is True
            and accepted.get("decision_logits_exact_frozen_baseline") is True
            and accepted.get("teacher_labels_used_at_deployment") is False
            and accepted.get("goal_coordinates_used") is False
            and float(accepted.get("late_frontier_minimum_baseline_margin", -1.0))
            == 0.025
        ):
            raise RuntimeError("v183 runtime acceptance is missing or drifted")
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            audit = details.get("v183_active_class_safe_audit") or {}
            if audit.get("schema") != "nav3r-v183-active-class-safe-early-fusion/v1":
                raise RuntimeError("v183 per-decision audit is missing")
            if not (
                audit.get("decision_logits_exact_frozen_baseline") is True
                and audit.get("goal_coordinates_used") is False
                and audit.get("teacher_labels_used") is False
                and audit.get("navigation_outcomes_used") is False
            ):
                raise RuntimeError("v183 deployment-only safety contract failed")
            index = int(audit["decision_index"])
            branch_open = bool(audit["accept_point_branch"])
            choose_object = bool(audit["online_choose_object"])
            if index <= 3:
                early_count += 1
                if branch_open or audit.get("early_forced_frontier") is not True:
                    raise RuntimeError("v183 changed a forced-frontier decision")
                rejection_reasons["early_forced_frontier"] += 1
            elif choose_object:
                late_object_count += 1
            else:
                late_frontier_count += 1
                if (
                    float(audit["active_top2_margin"]) < 0.025
                    and branch_open
                ):
                    raise RuntimeError("v183 opened an unsafe low-margin frontier")
            if bool(audit["point_decision_prediction_changed"]):
                rejection_reasons["point_decision_prediction_changed"] += 1
                if branch_open:
                    raise RuntimeError("v183 opened after a decision-class change")
            if (
                index > 3
                and not choose_object
                and float(audit["active_top2_margin"]) < 0.025
            ):
                rejection_reasons["late_frontier_low_margin"] += 1
            accepted_count += int(branch_open)
            decision_count += 1
            v182 = details.get("v182_layer34_quality_gate_audit") or {}
            gate = v182.get("gate_audit") or {}
            value = float(gate.get("mean_abs_gate", float("nan")))
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise RuntimeError("underlying v182 quality-gate audit is invalid")
            quality_gates.append(value)
    if decision_count < 1 or early_count < 1 or accepted_count < 1:
        raise RuntimeError("v183 did not exercise both exact-baseline and point branches")

    delta = {
        name: mean(
            float(correct[identity][name]) - float(baseline[identity][name])
            for identity in baseline
        )
        for name in METRICS
    }
    no_primary_regression = bool(
        delta["success_025m"] >= -1e-12 and delta["spl_025m"] >= -1e-12
    )
    output = {
        "schema": "nav3r-objectnav-v183-two-scene-analysis/v1",
        "status": "passed",
        "role": "online_safety_and_direction_pilot_not_final_efficacy_evidence",
        "episode_count": expected,
        "video_count": len(baseline_rows) + len(correct_rows),
        "decision_count": decision_count,
        "accepted_point_decision_count": accepted_count,
        "early_exact_baseline_decision_count": early_count,
        "late_object_decision_count": late_object_count,
        "late_frontier_decision_count": late_frontier_count,
        "rejection_reasons": rejection_reasons,
        "mean_abs_underlying_v182_quality_gate": mean(quality_gates),
        "baseline": summarize(baseline_rows),
        "correct": summarize(correct_rows),
        "correct_minus_baseline": delta,
        "expand_gate": {
            "definition": (
                "no SR@0.25 or SPL@0.25 regression and at least one live "
                "post-scan point-branch decision"
            ),
            "passed": no_primary_regression and accepted_count > 0,
        },
        "controls_deferred_until_broader_correct_cloud_gain": True,
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
