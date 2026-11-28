#!/usr/bin/env python3
"""Summarize semantic, controller, STOP, and evaluator behavior in MTU3D traces."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def finite(values: list[float]) -> list[float]:
    return [value for value in values if math.isfinite(value)]


def longest_action_run(actions: list[dict[str, Any]]) -> dict[str, Any]:
    best_action = None
    best_count = 0
    current_action = None
    current_count = 0
    for item in actions:
        action = str(item["action"])
        if action == current_action:
            current_count += 1
        else:
            current_action = action
            current_count = 1
        if current_count > best_count:
            best_action = current_action
            best_count = current_count
    return {"action": best_action, "count": best_count}


def summarize(row: dict[str, Any]) -> dict[str, Any]:
    decisions = row["decision_trace"]
    navigation = row["action_trace"][int(row["initial_scan_steps"]) :]
    object_decisions = [item for item in decisions if item["is_object_target"]]
    frontier_decisions = [item for item in decisions if not item["is_object_target"]]
    dtg = finite([float(item["evaluation_only_dtg_m"]) for item in navigation])
    snaps = finite([float(item["planner_target_snap_m"]) for item in navigation])
    object_actions = [
        item
        for item in navigation
        if int(item.get("object_confirmation_count", 0)) > 0
    ]
    stop_actions = [item for item in navigation if item["action"] == "STOP"]
    return {
        "identity_sha256": row["identity_sha256"],
        "scene_id": row["scene_id"],
        "episode_id": row["episode_id"],
        "category": row["object_category"],
        "goal_prompts": sorted({item["goal_prompt"] for item in decisions}),
        "steps": row["steps"],
        "path_length_m": row["path_length_m"],
        "initial_dtg_m": row["initial_dtg_m"],
        "minimum_trace_dtg_m": min(dtg),
        "final_dtg_m": row["final_dtg_m"],
        "stop_called": row["stop_called"],
        "success": row["success"],
        "decision_count": len(decisions),
        "object_decision_count": len(object_decisions),
        "frontier_decision_count": len(frontier_decisions),
        "first_object_decision_step": (
            int(object_decisions[0]["step"]) if object_decisions else None
        ),
        "object_target_count": len(
            {tuple(round(float(value), 2) for value in item["target_world"])
             for item in object_decisions}
        ),
        "object_confirmation_max": max(
            [int(item["object_confirmation_count"]) for item in decisions],
            default=0,
        ),
        "frontier_probability_min": min(
            float(item["details"]["frontier_probability"]) for item in decisions
        ),
        "frontier_probability_max": max(
            float(item["details"]["frontier_probability"]) for item in decisions
        ),
        "native_object_count_first_decision": int(
            decisions[0]["details"]["cumulative_object_count_after_merge"]
        ),
        "native_object_count_last_decision": int(
            decisions[-1]["details"]["cumulative_object_count_after_merge"]
        ),
        "action_counts": dict(Counter(item["action"] for item in navigation)),
        "longest_primitive_action_run": longest_action_run(navigation),
        "model_ranked_frontier_fallback_count": sum(
            item.get("model_ranked_frontier_fallback") is not None
            for item in decisions
        ),
        "frontier_memory_reset_count": sum(
            bool(item.get("frontier_memory_reset")) for item in decisions
        ),
        "frontier_terminal_escape_forward_count": sum(
            bool(item.get("frontier_terminal_escape_forward"))
            for item in navigation
        ),
        "planner_status_counts": dict(
            Counter(item["planner_status"] for item in navigation)
        ),
        "collision_count": row["collisions"],
        "planner_target_snap_m_min": min(snaps),
        "planner_target_snap_m_max": max(snaps),
        "object_phase_min_dtg_m": (
            min(float(item["evaluation_only_dtg_m"]) for item in object_actions)
            if object_actions else None
        ),
        "stop_actions": [
            {
                "step": item["step"],
                "dtg_m": item["evaluation_only_dtg_m"],
                "object_reached_reason": item["object_reached_reason"],
                "confirmation_count": item["object_confirmation_count"],
                "target_distance_m": item["target_distance_m"],
                "terminal_distance_m": item["terminal_distance_m"],
                "target_snap_m": item["planner_target_snap_m"],
            }
            for item in stop_actions
        ],
        "redecision_reason_counts": dict(
            Counter(item["decision_reason"] for item in decisions)
        ),
    }


def main() -> None:
    args = parse_args()
    payload = {
        "schema": "nav3r-mtu3d-baseline-trace-diagnosis/v1",
        "episodes": [summarize(row) for row in read_jsonl(args.record)],
    }
    rendered = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
