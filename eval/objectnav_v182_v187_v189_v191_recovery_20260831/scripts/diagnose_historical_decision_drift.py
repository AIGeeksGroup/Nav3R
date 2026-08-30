#!/usr/bin/env python3
"""Quantify internal decision drift for one historical/reproduced rollout pair."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any


def find_row(path: Path, identity: str) -> dict[str, Any]:
    sources = [path] if path.is_file() else sorted(path.rglob("records_*.jsonl"))
    matches: list[dict[str, Any]] = []
    for source in sources:
        with source.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    row = json.loads(line)
                    if row.get("identity_sha256") == identity:
                        matches.append(row)
    if len(matches) != 1:
        raise RuntimeError(f"expected one row for {identity}, found {len(matches)}")
    return matches[0]


def argmax(values: list[float]) -> int | None:
    return max(range(len(values)), key=values.__getitem__) if values else None


def decision_projection(decision: dict[str, Any]) -> dict[str, Any]:
    details = decision.get("details") or {}
    return {
        "step": decision.get("step"),
        "phase": decision.get("phase"),
        "decision_reason": decision.get("decision_reason"),
        "target_world": decision.get("target_world"),
        "is_object_target": decision.get("is_object_target"),
        "raw_model_target_world": decision.get("raw_model_target_world"),
        "raw_model_is_object_target": decision.get("raw_model_is_object_target"),
        "failed_object_recovery_requested": decision.get(
            "failed_object_recovery_requested"
        ),
        "model_ranked_frontier_fallback": decision.get(
            "model_ranked_frontier_fallback"
        ),
        "object_confirmation_count": decision.get("object_confirmation_count"),
        "object_candidate_count": details.get("object_candidate_count"),
        "frontier_candidate_count": details.get("frontier_candidate_count"),
        "selected_object_index": details.get("selected_object_index"),
        "selected_frontier_index": details.get("selected_frontier_index"),
        "ground_argmax": argmax(details.get("ground_logits") or []),
        "decision_argmax": argmax(details.get("decision_logits") or []),
        "candidate_local_control_mode": (
            (details.get("pre_ptv3_coordinate_control") or {}).get("mode")
        ),
        "nav3r_adapter_kind": details.get("nav3r_adapter_kind"),
        "nav3r_point_branch_active": details.get("nav3r_point_branch_active"),
    }


def max_abs_difference(left: list[float], right: list[float]) -> float | None:
    if len(left) != len(right):
        return None
    if not left:
        return 0.0
    return max(abs(float(a) - float(b)) for a, b in zip(left, right))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--historical", type=Path, required=True)
    parser.add_argument("--reproduced", type=Path, required=True)
    parser.add_argument("--identity", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    historical = find_row(args.historical, args.identity)
    reproduced = find_row(args.reproduced, args.identity)
    old = historical.get("decision_trace") or []
    new = reproduced.get("decision_trace") or []
    old_projection = [decision_projection(item) for item in old]
    new_projection = [decision_projection(item) for item in new]

    ground_deltas: list[float] = []
    decision_deltas: list[float] = []
    for left, right in zip(old, new):
        left_details, right_details = left.get("details") or {}, right.get("details") or {}
        ground = max_abs_difference(
            left_details.get("ground_logits") or [],
            right_details.get("ground_logits") or [],
        )
        decision = max_abs_difference(
            left_details.get("decision_logits") or [],
            right_details.get("decision_logits") or [],
        )
        if ground is not None and math.isfinite(ground):
            ground_deltas.append(ground)
        if decision is not None and math.isfinite(decision):
            decision_deltas.append(decision)

    differing = [
        {
            "decision_index": index,
            "historical": left,
            "reproduced": right,
        }
        for index, (left, right) in enumerate(zip(old_projection, new_projection))
        if left != right
    ]
    payload = {
        "schema": "nav3r-objectnav-historical-decision-drift/v1",
        "identity_sha256": args.identity,
        "decision_count": {
            "historical": len(old),
            "reproduced": len(new),
        },
        "behavioral_decision_projection_exact": old_projection == new_projection,
        "differing_behavioral_decisions": differing,
        "maximum_absolute_ground_logit_difference": (
            max(ground_deltas) if ground_deltas else None
        ),
        "maximum_absolute_decision_logit_difference": (
            max(decision_deltas) if decision_deltas else None
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False))


if __name__ == "__main__":
    main()
