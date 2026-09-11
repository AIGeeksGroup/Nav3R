#!/usr/bin/env python3
"""Mechanistic paired diagnosis for the v171 fresh-66 closed-loop result."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np


def load(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for file in sorted(path.rglob("records_*.jsonl")):
        for line in file.read_text(encoding="utf-8").splitlines():
            if not line:
                continue
            row = json.loads(line)
            identity = str(row["identity_sha256"])
            if identity in rows:
                raise RuntimeError(f"duplicate identity: {identity}")
            rows[identity] = row
    return rows


def action_signature(action: dict[str, Any]) -> tuple[Any, ...]:
    return (
        action.get("phase"), action.get("action"),
        bool(action.get("collision", False)),
        round(float(action.get("displacement_m", 0.0)), 4),
    )


def candidate_signature(details: dict[str, Any]) -> tuple[Any, ...]:
    return (
        bool(details.get("is_object_decision")),
        details.get("selected_object_index"),
        details.get("selected_frontier_index"),
    )


def active_logits(details: dict[str, Any]) -> np.ndarray:
    logits = np.asarray(details.get("ground_logits") or [], dtype=np.float64)
    objects = int(details.get("object_candidate_count", 0))
    frontiers = int(details.get("frontier_candidate_count", 0))
    if bool(details.get("is_object_decision")):
        return logits[:objects]
    return logits[objects:objects + frontiers]


def margin(values: np.ndarray) -> float | None:
    if len(values) < 2:
        return None
    top = np.partition(values, -2)[-2:]
    return float(top.max() - top.min())


def same_candidates(left: dict[str, Any], right: dict[str, Any]) -> bool:
    a = np.asarray(left.get("candidate_locs_habitat_world_xyz") or [], dtype=np.float64)
    b = np.asarray(right.get("candidate_locs_habitat_world_xyz") or [], dtype=np.float64)
    return a.shape == b.shape and (a.size == 0 or np.allclose(a, b, atol=1.0e-4, rtol=0.0))


def common_prefix(base: dict[str, Any], correct: dict[str, Any]) -> dict[str, Any]:
    a = [x for x in base["action_trace"] if x.get("phase") != "initial_scan"]
    b = [x for x in correct["action_trace"] if x.get("phase") != "initial_scan"]
    common = 0
    for left, right in zip(a, b):
        if action_signature(left) != action_signature(right):
            break
        common += 1
    divergence_step = None
    if common < min(len(a), len(b)):
        divergence_step = min(int(a[common]["step"]), int(b[common]["step"]))
    base_decisions = {int(x["step"]): x for x in base["decision_trace"]}
    correct_decisions = {int(x["step"]): x for x in correct["decision_trace"]}
    rows = []
    for step in sorted(set(base_decisions) & set(correct_decisions)):
        if divergence_step is not None and step > divergence_step:
            continue
        left = base_decisions[step].get("details") or {}
        right = correct_decisions[step].get("details") or {}
        if not same_candidates(left, right):
            continue
        left_active, right_active = active_logits(left), active_logits(right)
        if left_active.shape != right_active.shape or left_active.size == 0:
            continue
        runtime = correct_decisions[step].get("zplusm_runtime") or {}
        rows.append({
            "step": step,
            "selected_changed": candidate_signature(left) != candidate_signature(right),
            "baseline_margin": margin(left_active),
            "correct_margin": margin(right_active),
            "active_logit_max_abs_delta": float(np.max(np.abs(right_active - left_active))),
            "active_candidate_count": int(left_active.size),
            "is_object_decision": bool(left.get("is_object_decision")),
            "point_coverage": float(right.get("ptv3_candidate_coverage_rate", 0.0)),
            "depth_error_p90_m": (
                float(runtime["metric_depth_error_p90_m"])
                if runtime.get("metric_depth_error_p90_m") is not None else None
            ),
        })
    return {
        "common_action_count": common,
        "first_action_divergence_step": divergence_step,
        "same_state_decisions": rows,
    }


def avg(rows: list[dict[str, Any]], field: str) -> float | None:
    values = [float(row[field]) for row in rows if row.get(field) is not None]
    return mean(values) if values else None


def group_summary(pairs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "episode_count": len(pairs),
        "sr025_baseline": mean(float(x["baseline"]["success_025m"]) for x in pairs),
        "sr025_correct": mean(float(x["correct"]["success_025m"]) for x in pairs),
        "sr025_gain": mean(float(x["correct"]["success_025m"] - x["baseline"]["success_025m"]) for x in pairs),
        "spl025_gain": mean(float(x["correct"]["spl_025m"] - x["baseline"]["spl_025m"]) for x in pairs),
        "softspl_gain": mean(float(x["correct"]["soft_spl"] - x["baseline"]["soft_spl"]) for x in pairs),
        "dtg_benefit_m": mean(float(x["baseline"]["final_dtg_m"] - x["correct"]["final_dtg_m"]) for x in pairs),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    base = load(args.root / "baseline")
    correct = load(args.root / "seed42_correct")
    if len(base) != 66 or set(base) != set(correct):
        raise RuntimeError("fresh66 identity pairing failed")
    pairs = []
    decisions = []
    for identity in sorted(base):
        left, right = base[identity], correct[identity]
        prefix = common_prefix(left, right)
        sr_gain = float(right["success_025m"] - left["success_025m"])
        label = "rescue" if sr_gain > 0 else "harm" if sr_gain < 0 else "tie"
        pair = {
            "identity_sha256": identity,
            "scene_id": left["scene_id"],
            "object_category": left["object_category"],
            "initial_dtg_m": float(left["initial_dtg_m"]),
            "baseline": {name: float(left[name]) for name in (
                "success_025m", "spl_025m", "soft_spl", "final_dtg_m"
            )},
            "correct": {name: float(right[name]) for name in (
                "success_025m", "spl_025m", "soft_spl", "final_dtg_m"
            )},
            "sr025_outcome": label,
            "prefix": prefix,
        }
        pairs.append(pair)
        for row in prefix["same_state_decisions"]:
            decisions.append({**row, "episode_identity_sha256": identity, "episode_outcome": label})

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        by_category[pair["object_category"]].append(pair)
    dtg_values = np.asarray([pair["initial_dtg_m"] for pair in pairs], dtype=np.float64)
    cut1, cut2 = np.quantile(dtg_values, [1 / 3, 2 / 3])
    difficulty: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for pair in pairs:
        key = "near" if pair["initial_dtg_m"] <= cut1 else "mid" if pair["initial_dtg_m"] <= cut2 else "far"
        difficulty[key].append(pair)

    episodes_with_divergence = [p for p in pairs if p["prefix"]["first_action_divergence_step"] is not None]
    changed = [row for row in decisions if row["selected_changed"]]
    by_outcome: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in changed:
        by_outcome[row["episode_outcome"]].append(row)
    first_changed = []
    for pair in pairs:
        rows = [row for row in pair["prefix"]["same_state_decisions"] if row["selected_changed"]]
        if rows:
            first_changed.append({**rows[0], "episode_outcome": pair["sr025_outcome"]})

    output = {
        "schema": "nav3r-objectnav-v171-fresh66-failure-diagnosis/v1",
        "status": "complete",
        "boundary": "post-hoc diagnosis only; no threshold from this val panel may be used for training or model selection",
        "overall": group_summary(pairs),
        "sr025_rescue_harm": {
            key: sum(pair["sr025_outcome"] == key for pair in pairs)
            for key in ("rescue", "tie", "harm")
        },
        "by_object_category": {key: group_summary(value) for key, value in sorted(by_category.items())},
        "by_initial_dtg_tertile": {
            "cutpoints_m": [float(cut1), float(cut2)],
            **{key: group_summary(difficulty[key]) for key in ("near", "mid", "far")},
        },
        "common_prefix": {
            "episode_count": len(pairs),
            "episodes_with_action_divergence": len(episodes_with_divergence),
            "same_state_decision_count": len(decisions),
            "selected_candidate_change_count": len(changed),
            "selected_candidate_change_rate": len(changed) / len(decisions) if decisions else 0.0,
            "first_selected_change_episode_count": len(first_changed),
            "all_changed_decisions": {
                "baseline_margin_mean": avg(changed, "baseline_margin"),
                "baseline_margin_median": median([x["baseline_margin"] for x in changed if x["baseline_margin"] is not None]) if changed else None,
                "point_logit_delta_mean": avg(changed, "active_logit_max_abs_delta"),
                "point_coverage_mean": avg(changed, "point_coverage"),
                "depth_error_p90_mean_m": avg(changed, "depth_error_p90_m"),
            },
            "changed_decisions_by_episode_outcome": {
                key: {
                    "count": len(by_outcome[key]),
                    "baseline_margin_mean": avg(by_outcome[key], "baseline_margin"),
                    "point_logit_delta_mean": avg(by_outcome[key], "active_logit_max_abs_delta"),
                    "point_coverage_mean": avg(by_outcome[key], "point_coverage"),
                    "depth_error_p90_mean_m": avg(by_outcome[key], "depth_error_p90_m"),
                }
                for key in ("rescue", "tie", "harm")
            },
            "first_changed_decision_by_episode_outcome": {
                key: {
                    "episode_count": sum(x["episode_outcome"] == key for x in first_changed),
                    "baseline_margin_mean": avg([x for x in first_changed if x["episode_outcome"] == key], "baseline_margin"),
                    "point_logit_delta_mean": avg([x for x in first_changed if x["episode_outcome"] == key], "active_logit_max_abs_delta"),
                    "point_coverage_mean": avg([x for x in first_changed if x["episode_outcome"] == key], "point_coverage"),
                    "depth_error_p90_mean_m": avg([x for x in first_changed if x["episode_outcome"] == key], "depth_error_p90_m"),
                }
                for key in ("rescue", "tie", "harm")
            },
        },
        "pairs": pairs,
    }
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "pairs"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
