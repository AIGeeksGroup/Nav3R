#!/usr/bin/env python3
"""Predeclared development analysis for the v185 ZPlusM scheduler."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean
from typing import Any

import numpy as np


METRICS = (
    "success_010m",
    "success_025m",
    "spl_010m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "collision_per_action_rate",
)


def read_rows(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for file in sorted(path.rglob("records_*.jsonl"))
        for line in file.read_text(encoding="utf-8").splitlines()
        if line
    ]


def index_rows(
    rows: list[dict[str, Any]], expected: set[str], label: str
) -> dict[str, dict[str, Any]]:
    rows = [row for row in rows if str(row.get("identity_sha256")) in expected]
    indexed = {str(row["identity_sha256"]): row for row in rows}
    if len(rows) != len(expected) or set(indexed) != expected:
        raise RuntimeError(f"{label}: incomplete/duplicate identity panel")
    if any(row.get("status") != "complete" for row in rows):
        raise RuntimeError(f"{label}: incomplete episode")
    for row in rows:
        video = Path(str(row.get("video", "")))
        if not video.is_file() or video.stat().st_size <= 1000:
            raise RuntimeError(f"{label}: missing/truncated video")
    return indexed


def summary(indexed: dict[str, dict[str, Any]]) -> dict[str, float]:
    return {
        metric: mean(float(row[metric]) for row in indexed.values())
        for metric in METRICS
    }


def scene_bootstrap(
    pairs: list[dict[str, Any]], metric: str, *, seed: int, samples: int = 20_000
) -> list[float]:
    grouped: dict[str, list[float]] = defaultdict(list)
    for pair in pairs:
        delta = float(pair["correct"][metric]) - float(pair["baseline"][metric])
        if metric in {"final_dtg_m", "collision_per_action_rate"}:
            delta = -delta
        grouped[str(pair["scene_id"])].append(delta)
    scene_values = np.asarray(
        [mean(values) for _, values in sorted(grouped.items())], dtype=np.float64
    )
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(scene_values), size=(samples, len(scene_values)))
    values = scene_values[indices].mean(axis=1)
    return [float(value) for value in np.percentile(values, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-root", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    indices = [int(value) for value in args.indices.split(",") if value]
    if len(indices) != 24 or len(set(indices)) != 24:
        raise RuntimeError("v185 dev panel must contain exactly 24 unique indices")
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selected_rows = [selection["episodes"][index] for index in indices]
    categories: dict[str, int] = defaultdict(int)
    for row in selected_rows:
        categories[str(row["object_category"])] += 1
    if set(categories.values()) != {4} or len(categories) != 6:
        raise RuntimeError("v185 dev panel is not four episodes per category")
    expected = {str(row["identity_sha256"]) for row in selected_rows}
    baseline = index_rows(read_rows(args.baseline_root), expected, "baseline")
    correct = index_rows(read_rows(args.new_root / "correct"), expected, "correct")
    base_summary = summary(baseline)
    correct_summary = summary(correct)
    delta = {
        metric: correct_summary[metric] - base_summary[metric] for metric in METRICS
    }

    attempted = accepted = deferred = translation_requests = 0
    request_mismatch = invalid_translation = target_dependency = 0
    zero_total = zero_exact = decision_total = decision_exact = 0
    point_accepted = 0
    for row in correct.values():
        if row.get("zplusm_navigation_update_schedule") != "defer_until_translation":
            raise RuntimeError("record did not preserve the v185 scheduler mode")
        for action in row.get("action_trace") or []:
            response = (
                action.get("scan_update")
                if action.get("phase") == "initial_scan"
                else action.get("navigation_point_update")
            ) or {}
            runtime = response.get("zplusm_runtime") or {}
            flag = runtime.get("zplusm_update_accepted")
            if flag is not None:
                attempted += 1
                accepted += int(bool(flag))
            if action.get("phase") != "navigation":
                continue
            schedule = action.get("navigation_point_update_schedule") or {}
            if schedule.get("mode") != "defer_until_translation":
                raise RuntimeError("navigation schedule trace is missing")
            requested = schedule.get("request_update") is True
            request_mismatch += int(requested != bool(response))
            deferred += int(schedule.get("reason") == "deferred_until_translation")
            if schedule.get("reason") == "translation_available":
                translation_requests += 1
                invalid_translation += int(
                    schedule.get("preceding_action") != "MOVE_FORWARD"
                    or float(schedule.get("preceding_displacement_m", 0.0))
                    < float(schedule.get("minimum_translation_m", 0.05))
                )
            target_dependency += int(
                schedule.get("uses_goal_category") is not False
                or schedule.get("uses_goal_coordinates") is not False
                or schedule.get("uses_teacher_label") is not False
                or schedule.get("uses_episode_outcome") is not False
                or schedule.get("deferred_view_retained_in_history") is not True
            )
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            shared = details.get("shared_counterfactual_audit_v152") or {}
            zero_total += 1
            zero_exact += int(shared.get("strict_zero_identity_passed") is True)
            v183 = details.get("v183_active_class_safe_audit") or {}
            decision_total += 1
            decision_exact += int(
                v183.get("decision_logits_exact_frozen_baseline") is True
            )
            point_accepted += int(v183.get("accept_point_branch") is True)
    pairs = [
        {
            "identity_sha256": identity,
            "scene_id": baseline[identity]["scene_id"],
            "object_category": baseline[identity]["object_category"],
            "baseline": {metric: float(baseline[identity][metric]) for metric in METRICS},
            "correct": {metric: float(correct[identity][metric]) for metric in METRICS},
        }
        for identity in sorted(expected)
    ]
    performance_small_gain = bool(
        delta["success_025m"] > 0.0
        or delta["spl_025m"] > 0.0
        or (delta["soft_spl"] > 0.0 and delta["final_dtg_m"] < 0.0)
    )
    checks = {
        "paired_24_complete": len(correct) == 24,
        "balanced_four_per_category": set(categories.values()) == {4},
        "zplusm_acceptance_at_least_090": accepted / max(attempted, 1) >= 0.90,
        "deferred_and_translation_paths_exercised": deferred > 0
        and translation_requests > 0,
        "request_response_exact": request_mismatch == 0,
        "translation_rule_exact": invalid_translation == 0,
        "scheduler_target_independent_and_views_retained": target_dependency == 0,
        "same_state_zero_exact": zero_total > 0 and zero_total == zero_exact,
        "decision_logits_exact": decision_total > 0 and decision_total == decision_exact,
        "point_branch_accepted": point_accepted > 0,
        "correct_above_baseline_small_gain_025": performance_small_gain,
    }
    output = {
        "schema": "nav3r-objectnav-v185-scheduler-dev24-analysis/v1",
        "status": "passed" if all(checks.values()) else "failed",
        "checks": checks,
        "indices": indices,
        "episode_count": 24,
        "scene_count": len({row["scene_id"] for row in selected_rows}),
        "category_counts": dict(sorted(categories.items())),
        "baseline": base_summary,
        "correct": correct_summary,
        "correct_minus_baseline": delta,
        "scene_cluster_bootstrap_ci95_benefit": {
            metric: scene_bootstrap(pairs, metric, seed=2026082305 + offset)
            for offset, metric in enumerate(METRICS)
        },
        "zplusm": {
            "accepted": accepted,
            "attempted": attempted,
            "acceptance_rate": accepted / max(attempted, 1),
            "deferred_navigation_observations": deferred,
            "translation_update_requests": translation_requests,
        },
        "causal_audit": {
            "same_state_zero_total": zero_total,
            "same_state_zero_exact": zero_exact,
            "decision_total": decision_total,
            "decision_exact": decision_exact,
            "point_accepted": point_accepted,
        },
        "pairs": pairs,
        "claim_scope": "development_only_reused_v184_identities",
    }
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if output["status"] != "passed":
        raise RuntimeError(f"v185 dev24 failed: {checks}")
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
