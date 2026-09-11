#!/usr/bin/env python3
"""Diagnose baseline versus PTv3-zero replay divergence without using efficacy metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any


METRICS = (
    "success_010m", "spl_010m", "success_025m", "spl_025m", "soft_spl",
    "final_dtg_m", "collision_per_action_rate", "path_length_m", "steps",
)


def load(path: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        identity = str(row["identity_sha256"])
        if identity in rows:
            raise RuntimeError(f"duplicate identity: {identity}")
        rows[identity] = row
    return rows


def action_names(row: dict[str, Any]) -> list[str]:
    return [str(item.get("action", item.get("action_id"))).upper() for item in row["action_trace"]]


def stable_hash(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def summarize_decision(decision: dict[str, Any]) -> dict[str, Any]:
    details = decision.get("details") or {}
    keep = (
        "decision_index", "selected_candidate_index", "selected_candidate_type",
        "selected_candidate_score", "nav3r_ground_max_abs_delta",
        "nav3r_decision_max_abs_delta", "nav3r_point_branch_active",
        "nav3r_no_point_baseline_abstention", "frontier_count", "object_count",
        "selected_frontier_index", "selected_object_index",
    )
    output = {key: decision[key] for key in keep if key in decision}
    output.update({key: details[key] for key in keep if key in details})
    output["step"] = decision.get("step")
    output["target_world"] = decision.get("target_world")
    for key in ("decision_logits", "ground_logits"):
        values = details.get(key)
        if isinstance(values, list) and values:
            order = sorted(range(len(values)), key=lambda index: float(values[index]), reverse=True)
            output[f"{key}_summary"] = {
                "count": len(values),
                "argmax": order[0],
                "top1": float(values[order[0]]),
                "margin": (
                    float(values[order[0]]) - float(values[order[1]])
                    if len(order) > 1 else math.inf
                ),
            }
    output["decision_sha256"] = stable_hash(decision)
    return output


def max_abs_delta(left: Any, right: Any) -> float | None:
    if not isinstance(left, list) or not isinstance(right, list) or len(left) != len(right):
        return None
    return max((abs(float(a) - float(b)) for a, b in zip(left, right)), default=0.0)


def matched_decisions(
    baseline: list[dict[str, Any]], zero: list[dict[str, Any]], first_divergence: int | None
) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for index, (left, right) in enumerate(zip(baseline, zero)):
        left_details = left.get("details") or {}
        right_details = right.get("details") or {}
        left_step = int(left.get("step", -1))
        right_step = int(right.get("step", -1))
        if first_divergence is not None and min(left_step, right_step) > first_divergence:
            break
        pairs.append({
            "ordinal": index,
            "baseline_step": left_step,
            "zero_step": right_step,
            "step_equal": left_step == right_step,
            "candidate_locations_exact": (
                left_details.get("candidate_locs_habitat_world_xyz")
                == right_details.get("candidate_locs_habitat_world_xyz")
            ),
            "ground_logits_max_abs_delta": max_abs_delta(
                left_details.get("ground_logits"), right_details.get("ground_logits")
            ),
            "decision_logits_max_abs_delta": max_abs_delta(
                left_details.get("decision_logits"), right_details.get("decision_logits")
            ),
            "baseline": summarize_decision(left),
            "zero": summarize_decision(right),
        })
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--zero", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = load(args.baseline)
    zero = load(args.zero)
    if set(baseline) != set(zero):
        raise RuntimeError("identity sets differ")

    episodes: list[dict[str, Any]] = []
    for identity in sorted(baseline):
        left = baseline[identity]
        right = zero[identity]
        left_actions = action_names(left)
        right_actions = action_names(right)
        shared = min(len(left_actions), len(right_actions))
        first_divergence = next(
            (index for index in range(shared) if left_actions[index] != right_actions[index]),
            None,
        )
        if first_divergence is None and len(left_actions) != len(right_actions):
            first_divergence = shared
        window_start = max(0, (first_divergence or 0) - 3)
        window_end = min(max(len(left_actions), len(right_actions)), (first_divergence or 0) + 4)
        baseline_decisions = left.get("decision_trace") or []
        zero_decisions = right.get("decision_trace") or []
        episodes.append({
            "identity_sha256": identity,
            "scene_id": left.get("scene_id"),
            "episode_id": left.get("episode_id"),
            "action_exact": left_actions == right_actions,
            "metric_exact": all(float(left[key]) == float(right[key]) for key in METRICS),
            "baseline_action_count": len(left_actions),
            "zero_action_count": len(right_actions),
            "first_action_divergence": first_divergence,
            "action_window": {
                "start": window_start,
                "end": window_end,
                "baseline": left_actions[window_start:window_end],
                "zero": right_actions[window_start:window_end],
            },
            "baseline_decision_count": len(baseline_decisions),
            "zero_decision_count": len(zero_decisions),
            "baseline_first_decision": (
                summarize_decision(baseline_decisions[0]) if baseline_decisions else None
            ),
            "zero_first_decision": (
                summarize_decision(zero_decisions[0]) if zero_decisions else None
            ),
            "matched_decisions_through_first_action_divergence": matched_decisions(
                baseline_decisions, zero_decisions, first_divergence
            ),
        })

    payload = {
        "schema": "nav3r-cpl-zero-replay-diagnosis/v1",
        "baseline": str(args.baseline),
        "zero": str(args.zero),
        "episodes": episodes,
    }
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
