#!/usr/bin/env python3
"""Outcome-independent stratified diagnostics for completed v191 fresh320."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Callable


SCHEMA = "nav3r-objectnav-v191-fresh320-diagnostics/v1"
CONDITIONS = ("baseline", "correct", "raw_rgbd")
METRICS = ("success_025m", "spl_025m", "soft_spl", "final_dtg_m")
LOWER_IS_BETTER = {"final_dtg_m"}
DTG_BINS = ((0.0, 3.0), (3.0, 5.0), (5.0, 10.0), (10.0, float("inf")))


def read_rows(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row.get("identity_sha256", ""))
            if not identity or identity in rows:
                raise RuntimeError(f"invalid/duplicate identity: {identity}")
            if row.get("status") != "complete":
                raise RuntimeError("v191 diagnostic input contains incomplete episode")
            rows[identity] = row
    return rows


def benefit(treatment: float, reference: float, metric: str) -> float:
    delta = treatment - reference
    return -delta if metric in LOWER_IS_BETTER else delta


def summarize_subset(
    rows: dict[str, dict[str, dict[str, Any]]], identities: list[str]
) -> dict[str, Any]:
    summaries = {
        condition: {
            metric: mean(float(rows[condition][identity][metric]) for identity in identities)
            for metric in METRICS
        }
        for condition in CONDITIONS
    }
    comparisons = {}
    for reference in ("baseline", "raw_rgbd"):
        comparisons[f"correct_vs_{reference}"] = {
            metric: benefit(
                summaries["correct"][metric], summaries[reference][metric], metric
            )
            for metric in METRICS
        }
    return {"episode_count": len(identities), "summaries": summaries, "comparisons": comparisons}


def strata(
    rows: dict[str, dict[str, dict[str, Any]]],
    key: Callable[[dict[str, Any]], str],
) -> dict[str, Any]:
    groups: dict[str, list[str]] = defaultdict(list)
    for identity, row in rows["baseline"].items():
        groups[key(row)].append(identity)
    return {
        label: summarize_subset(rows, sorted(identities))
        for label, identities in sorted(groups.items())
    }


def dtg_bin(row: dict[str, Any]) -> str:
    value = float(row["initial_dtg_m"])
    for low, high in DTG_BINS:
        if low <= value < high:
            return f"[{low:g},{high:g})"
    raise AssertionError(value)


def update_acceptance(row: dict[str, Any]) -> float | None:
    requests = int(row.get("initial_scan_geometry_update_requests", 0)) + int(
        row.get("navigation_geometry_update_requests", 0)
    )
    accepted = int(row.get("initial_scan_successful_point_updates", 0)) + int(
        row.get("navigation_successful_point_updates", 0)
    )
    return accepted / requests if requests > 0 else None


def action_signature(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def first_divergence(left: list[Any], right: list[Any]) -> int | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if action_signature(a) != action_signature(b):
            return index
    if len(left) != len(right):
        return min(len(left), len(right))
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    if len(expected) != 320:
        raise RuntimeError("v191 diagnostic requires the fixed fresh320 selection")
    rows = {condition: read_rows(args.root / condition) for condition in CONDITIONS}
    if any(set(rows[condition]) != expected for condition in CONDITIONS):
        raise RuntimeError("v191 diagnostic identity set drifted")

    transitions: dict[str, list[str]] = defaultdict(list)
    divergences: list[int] = []
    same_trace = 0
    for identity in sorted(expected):
        baseline_success = bool(rows["baseline"][identity]["success_025m"])
        correct_success = bool(rows["correct"][identity]["success_025m"])
        label = (
            "rescue" if not baseline_success and correct_success else
            "harm" if baseline_success and not correct_success else
            "both_success" if baseline_success and correct_success else
            "both_fail"
        )
        transitions[label].append(identity)
        divergence = first_divergence(
            list(rows["baseline"][identity].get("action_trace", [])),
            list(rows["correct"][identity].get("action_trace", [])),
        )
        if divergence is None:
            same_trace += 1
        else:
            divergences.append(divergence)

    transition_report = {}
    for label in ("rescue", "harm", "both_success", "both_fail"):
        identities = transitions.get(label, [])
        acceptances = [
            value
            for identity in identities
            if (value := update_acceptance(rows["correct"][identity])) is not None
        ]
        transition_report[label] = {
            "episode_count": len(identities),
            "correct_zplusm_update_acceptance_mean": (
                mean(acceptances) if acceptances else None
            ),
        }

    payload = {
        "schema": SCHEMA,
        "episode_count": 320,
        "conditions": list(CONDITIONS),
        "overall": summarize_subset(rows, sorted(expected)),
        "by_object_category": strata(rows, lambda row: str(row["object_category"])),
        "by_initial_dtg_fixed_bin_m": strata(rows, dtg_bin),
        "success025_transitions": transition_report,
        "action_trace": {
            "same_trace_episode_count": same_trace,
            "diverged_episode_count": len(divergences),
            "first_divergence_action_median": median(divergences) if divergences else None,
            "first_divergence_action_min": min(divergences) if divergences else None,
            "first_divergence_action_max": max(divergences) if divergences else None,
        },
        "diagnostics_used_for_model_or_threshold_selection": False,
        "fixed_dtg_bins_m": [
            [low, None if math.isinf(high) else high] for low, high in DTG_BINS
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"episode_count": 320, "transitions": {k: len(v) for k, v in transitions.items()}}))


if __name__ == "__main__":
    main()
