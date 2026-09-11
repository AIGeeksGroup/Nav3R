#!/usr/bin/env python3
"""Diagnose baseline versus PTv3-zero ObjectNav mismatches without changing gates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from analyze_objectnav_v183_fresh66 import (
    METRICS,
    first_sequence_difference,
    metric_value,
    primitive_action_sequence,
    records_under,
    scene_bootstrap,
    summarize,
)


EXPECTED = 66


def by_identity(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {str(row["identity_sha256"]): row for row in rows}


def compact_scalars(value: Any) -> Any:
    """Keep scalar audit fields while excluding tensors and bulky nested payloads."""

    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, list) and len(value) <= 12:
        compact = [compact_scalars(item) for item in value]
        if all(item is not None or source is None for item, source in zip(compact, value)):
            return compact
    if isinstance(value, dict):
        result = {
            str(key): compact_scalars(item)
            for key, item in value.items()
            if item is None or isinstance(item, (bool, int, float, str))
        }
        return result
    return None


def compact_decisions(row: dict[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    for decision in row.get("decision_trace") or []:
        compact = compact_scalars(decision)
        assert isinstance(compact, dict)
        details = compact_scalars(decision.get("details") or {})
        if isinstance(details, dict):
            compact["details"] = details
        result.append(compact)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--main-root", type=Path, required=True)
    parser.add_argument("--control-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline_rows = records_under(args.main_root / "baseline", EXPECTED)
    correct_rows = records_under(args.main_root / "correct", EXPECTED)
    coordinate_rows = records_under(args.control_root / "coordinate", EXPECTED)
    zero_rows = records_under(args.control_root / "ptv3_zero", EXPECTED)
    baseline = by_identity(baseline_rows)
    correct = by_identity(correct_rows)
    coordinate = by_identity(coordinate_rows)
    zero = by_identity(zero_rows)
    if not (set(baseline) == set(correct) == set(coordinate) == set(zero)):
        raise RuntimeError("identity mismatch")

    action_exact = 0
    metric_exact = 0
    metric_exact_counts = {name: 0 for name in METRICS}
    metric_max_abs_delta = {name: 0.0 for name in METRICS}
    mismatches: list[dict[str, Any]] = []
    for identity in sorted(baseline):
        base = baseline[identity]
        test = zero[identity]
        base_actions = primitive_action_sequence(base)
        test_actions = primitive_action_sequence(test)
        first_diff = first_sequence_difference(base_actions, test_actions)
        action_is_exact = first_diff is None
        action_exact += int(action_is_exact)
        deltas = {
            name: metric_value(test, name) - metric_value(base, name)
            for name in METRICS
        }
        exact_by_metric = {name: delta == 0.0 for name, delta in deltas.items()}
        for name, exact in exact_by_metric.items():
            metric_exact_counts[name] += int(exact)
            metric_max_abs_delta[name] = max(metric_max_abs_delta[name], abs(deltas[name]))
        all_metrics_exact = all(exact_by_metric.values())
        metric_exact += int(all_metrics_exact)
        if not action_is_exact or not all_metrics_exact:
            base_trace = base.get("action_trace") or []
            test_trace = test.get("action_trace") or []
            window_start = max(0, (first_diff or 0) - 5)
            window_end = (first_diff or 0) + 6
            mismatches.append(
                {
                    "identity_sha256": identity,
                    "scene_id": base["scene_id"],
                    "episode_id": base["episode_id"],
                    "object_category": base["object_category"],
                    "baseline_action_count": len(base_actions),
                    "ptv3_zero_action_count": len(test_actions),
                    "first_action_difference": first_diff,
                    "baseline_action_at_difference": (
                        base_actions[first_diff]
                        if first_diff is not None and first_diff < len(base_actions)
                        else None
                    ),
                    "ptv3_zero_action_at_difference": (
                        test_actions[first_diff]
                        if first_diff is not None and first_diff < len(test_actions)
                        else None
                    ),
                    "metric_delta_ptv3_zero_minus_baseline": deltas,
                    "baseline_metrics": {
                        name: metric_value(base, name) for name in METRICS
                    },
                    "ptv3_zero_metrics": {
                        name: metric_value(test, name) for name in METRICS
                    },
                    "baseline_action_window": [
                        compact_scalars(item) for item in base_trace[window_start:window_end]
                    ],
                    "ptv3_zero_action_window": [
                        compact_scalars(item) for item in test_trace[window_start:window_end]
                    ],
                    "baseline_decisions": compact_decisions(base),
                    "ptv3_zero_decisions": compact_decisions(test),
                }
            )

    summaries = {
        "baseline": summarize(baseline_rows),
        "correct": summarize(correct_rows),
        "coordinate": summarize(coordinate_rows),
        "ptv3_zero": summarize(zero_rows),
    }
    correct_minus_coordinate = {
        name: summaries["correct"][name] - summaries["coordinate"][name]
        for name in METRICS
    }
    pairs = [
        {
            "identity_sha256": identity,
            "scene_id": baseline[identity]["scene_id"],
            "correct": {
                name: metric_value(correct[identity], name) for name in METRICS
            },
            "baseline": {
                name: metric_value(coordinate[identity], name) for name in METRICS
            },
        }
        for identity in sorted(baseline)
    ]
    coordinate_bootstrap = {
        name: scene_bootstrap(pairs, name, larger_is_better)
        for name, larger_is_better in METRICS.items()
    }
    coordinate_changes: list[float] = []
    grid_changes: list[float] = []
    coordinate_decisions = 0
    coordinate_reencoded = 0
    for row in coordinate_rows:
        for decision in row.get("decision_trace") or []:
            audit = ((decision.get("details") or {}).get("pre_ptv3_coordinate_control") or {})
            if audit:
                coordinate_decisions += 1
                coordinate_changes.append(float(audit.get("coordinate_changed_fraction", 0.0)))
                grid_changes.append(float(audit.get("grid_coordinate_changed_fraction", 0.0)))
                coordinate_reencoded += int(audit.get("ptv3_reencoded_after_intervention") is True)
    coordinate_action_divergence = sum(
        first_sequence_difference(
            primitive_action_sequence(correct[identity]),
            primitive_action_sequence(coordinate[identity]),
        )
        is not None
        for identity in baseline
    )
    zero_logit_decisions = 0
    zero_logit_exact = 0
    for row in zero_rows:
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            zero_logit_decisions += 1
            zero_logit_exact += int(
                float(details.get("nav3r_ground_max_abs_delta", -1.0)) == 0.0
                and float(details.get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
            )
    causal_small_gain = bool(
        correct_minus_coordinate["success_025m"] > 0.0
        or correct_minus_coordinate["spl_025m"] > 0.0
        or (
            correct_minus_coordinate["soft_spl"] > 0.0
            and correct_minus_coordinate["final_dtg_m"] < 0.0
        )
    )
    preregistered_zero_exact = action_exact == EXPECTED and metric_exact == EXPECTED
    output = {
        "schema": "nav3r-objectnav-v183-ptv3zero-mismatch-diagnostic/v1",
        "status": "diagnostic_only_no_gate_change",
        "episode_count": EXPECTED,
        "primitive_action_exact_count": action_exact,
        "metric_vector_exact_count": metric_exact,
        "metric_exact_counts": metric_exact_counts,
        "metric_max_abs_delta": metric_max_abs_delta,
        "summaries": summaries,
        "correct_minus_coordinate": correct_minus_coordinate,
        "correct_vs_coordinate_scene_cluster_bootstrap": coordinate_bootstrap,
        "coordinate_control_audit": {
            "decision_count": coordinate_decisions,
            "ptv3_reencoded_count": coordinate_reencoded,
            "coordinate_changed_fraction_min": min(coordinate_changes),
            "coordinate_changed_fraction_mean": mean(coordinate_changes),
            "grid_coordinate_changed_fraction_min": min(grid_changes),
            "correct_coordinate_action_trajectory_divergence_count": coordinate_action_divergence,
        },
        "ptv3_zero_logit_audit": {
            "decision_count": zero_logit_decisions,
            "ground_and_decision_logits_exact_count": zero_logit_exact,
        },
        "causal_small_gain_effect_condition": causal_small_gain,
        "preregistered_ptv3_zero_exact_condition": preregistered_zero_exact,
        "preregistered_control_panel_passed": causal_small_gain and preregistered_zero_exact,
        "correct_vs_coordinate_pairs": pairs,
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
