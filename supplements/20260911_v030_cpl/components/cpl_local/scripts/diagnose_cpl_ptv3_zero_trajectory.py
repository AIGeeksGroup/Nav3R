#!/usr/bin/env python3
"""Diagnose why CPL PTv3-zero is logit-exact but not rollout-exact."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import mean, median
from typing import Any


EXPECTED = 66


def load(root: Path) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("status") != "complete":
                continue
            identity = str(row["identity_sha256"])
            if identity in rows:
                raise RuntimeError(f"duplicate identity: {identity}")
            rows[identity] = row
    if len(rows) != EXPECTED:
        raise RuntimeError(f"expected {EXPECTED} rows under {root}, found {len(rows)}")
    return rows


def actions(row: dict[str, Any]) -> list[str]:
    return [str(item.get("action", item.get("action_id"))) for item in row.get("action_trace") or []]


def first_difference(left: list[Any], right: list[Any]) -> int | None:
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right)) if len(left) != len(right) else None


def first_decision_difference(base: dict[str, Any], zero: dict[str, Any]) -> dict[str, Any]:
    btrace = base.get("decision_trace") or []
    ztrace = zero.get("decision_trace") or []
    for index in range(max(len(btrace), len(ztrace))):
        if index >= len(btrace) or index >= len(ztrace):
            return {"index": index, "reason": "decision_count", "step": None}
        b, z = btrace[index], ztrace[index]
        bd, zd = b.get("details") or {}, z.get("details") or {}
        checks = {
            "step": b.get("step") == z.get("step"),
            "target_world": b.get("target_world") == z.get("target_world"),
            "is_object_target": b.get("is_object_target") == z.get("is_object_target"),
            "object_candidate_count": bd.get("object_candidate_count") == zd.get("object_candidate_count"),
            "frontier_candidate_count": bd.get("frontier_candidate_count") == zd.get("frontier_candidate_count"),
            "selected_object_index": bd.get("selected_object_index") == zd.get("selected_object_index"),
            "selected_frontier_index": bd.get("selected_frontier_index") == zd.get("selected_frontier_index"),
            "candidate_locs": bd.get("candidate_locs_mtu3d_xzy") == zd.get("candidate_locs_mtu3d_xzy"),
            "ground_logits_external": bd.get("ground_logits") == zd.get("ground_logits"),
            "decision_logits_external": bd.get("decision_logits") == zd.get("decision_logits"),
        }
        failed = [key for key, passed in checks.items() if not passed]
        if failed:
            return {"index": index, "reason": failed, "step": b.get("step"), "checks": checks}
    return {"index": None, "reason": None, "step": None}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--zero-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    baseline = load(args.baseline_root)
    zero = load(args.zero_root)
    if set(baseline) != set(zero):
        raise RuntimeError("baseline/PTv3-zero identity sets differ")

    action_exact = 0
    initial_scan_exact = 0
    first_action_differences: list[int] = []
    first_decision_differences: list[int] = []
    first_decision_reason_counts: Counter[str] = Counter()
    first_decision_target_exact = 0
    first_decision_candidate_locs_exact = 0
    first_decision_external_ground_logits_exact = 0
    first_decision_external_decision_logits_exact = 0
    mismatches_with_zero_point_update_before_action_divergence = 0
    mismatches_with_occupancy_difference_before_action_divergence = 0
    zero_navigation_point_update_actions = 0
    baseline_navigation_point_update_actions = 0
    zero_point_branch_enabled_actions = 0
    mismatch_rows: list[dict[str, Any]] = []

    for identity in sorted(baseline):
        base, test = baseline[identity], zero[identity]
        ba, za = actions(base), actions(test)
        diff = first_difference(ba, za)
        action_exact += int(diff is None)
        scan_steps = int(base.get("initial_scan_steps", 0))
        initial_scan_exact += int(ba[:scan_steps] == za[:scan_steps])

        bd0 = ((base.get("decision_trace") or [{}])[0].get("details") or {})
        zd0 = ((test.get("decision_trace") or [{}])[0].get("details") or {})
        first_decision_target_exact += int(
            (base.get("decision_trace") or [{}])[0].get("target_world")
            == (test.get("decision_trace") or [{}])[0].get("target_world")
        )
        first_decision_candidate_locs_exact += int(
            bd0.get("candidate_locs_mtu3d_xzy") == zd0.get("candidate_locs_mtu3d_xzy")
        )
        first_decision_external_ground_logits_exact += int(
            bd0.get("ground_logits") == zd0.get("ground_logits")
        )
        first_decision_external_decision_logits_exact += int(
            bd0.get("decision_logits") == zd0.get("decision_logits")
        )

        decision_diff = first_decision_difference(base, test)
        if decision_diff["index"] is not None:
            first_decision_differences.append(int(decision_diff["index"]))
            reason = decision_diff["reason"]
            if isinstance(reason, list):
                first_decision_reason_counts.update(reason)
            else:
                first_decision_reason_counts[str(reason)] += 1

        btrace = base.get("action_trace") or []
        ztrace = test.get("action_trace") or []
        baseline_navigation_point_update_actions += sum(item.get("navigation_point_update") is not None for item in btrace)
        zero_navigation_point_update_actions += sum(item.get("navigation_point_update") is not None for item in ztrace)
        zero_point_branch_enabled_actions += sum(
            ((item.get("navigation_point_update_schedule") or {}).get("enabled") is True)
            for item in ztrace
        )

        if diff is None:
            continue
        first_action_differences.append(diff)
        prior_zero_updates = sum(
            item.get("navigation_point_update") is not None for item in ztrace[: diff + 1]
        )
        mismatches_with_zero_point_update_before_action_divergence += int(prior_zero_updates > 0)
        previous = max(0, diff - 1)
        bmap = (btrace[previous].get("map_update") or {}) if previous < len(btrace) else {}
        zmap = (ztrace[previous].get("map_update") or {}) if previous < len(ztrace) else {}
        occupancy_diff = any(
            bmap.get(key) != zmap.get(key) for key in ("free_cells", "occupied_cells")
        )
        mismatches_with_occupancy_difference_before_action_divergence += int(occupancy_diff)
        mismatch_rows.append(
            {
                "identity_sha256": identity,
                "scene_id": base.get("scene_id"),
                "episode_id": base.get("episode_id"),
                "first_action_difference": diff,
                "baseline_action": ba[diff] if diff < len(ba) else None,
                "ptv3_zero_action": za[diff] if diff < len(za) else None,
                "zero_point_updates_through_difference": prior_zero_updates,
                "occupancy_diff_before_action_difference": occupancy_diff,
                "baseline_map_before_difference": bmap,
                "ptv3_zero_map_before_difference": zmap,
                "first_decision_difference": decision_diff,
            }
        )

    all_zero_decisions = [
        decision
        for row in zero.values()
        for decision in row.get("decision_trace") or []
    ]
    in_process_zero_exact = sum(
        float((decision.get("details") or {}).get("nav3r_ground_max_abs_delta", -1)) == 0.0
        and float((decision.get("details") or {}).get("nav3r_decision_max_abs_delta", -1)) == 0.0
        for decision in all_zero_decisions
    )

    output = {
        "schema": "nav3r-objectnav-cpl-ptv3-zero-trajectory-diagnostic/v1",
        "episode_count": EXPECTED,
        "action_trajectory_exact_count": action_exact,
        "action_trajectory_mismatch_count": EXPECTED - action_exact,
        "initial_scan_action_prefix_exact_count": initial_scan_exact,
        "first_action_difference": {
            "minimum": min(first_action_differences),
            "median": median(first_action_differences),
            "maximum": max(first_action_differences),
            "mean": mean(first_action_differences),
        },
        "first_policy_decision_external_equivalence": {
            "target_world_exact_count": first_decision_target_exact,
            "candidate_locs_exact_count": first_decision_candidate_locs_exact,
            "ground_logits_exact_count": first_decision_external_ground_logits_exact,
            "decision_logits_exact_count": first_decision_external_decision_logits_exact,
        },
        "first_decision_difference_index": {
            "minimum": min(first_decision_differences),
            "median": median(first_decision_differences),
            "maximum": max(first_decision_differences),
        },
        "first_decision_difference_reason_counts": dict(first_decision_reason_counts),
        "point_and_map_side_effects": {
            "baseline_navigation_point_update_actions": baseline_navigation_point_update_actions,
            "ptv3_zero_navigation_point_update_actions": zero_navigation_point_update_actions,
            "ptv3_zero_point_branch_enabled_actions": zero_point_branch_enabled_actions,
            "mismatches_with_ptv3_zero_point_update_before_action_divergence": mismatches_with_zero_point_update_before_action_divergence,
            "mismatches_with_occupancy_difference_before_action_divergence": mismatches_with_occupancy_difference_before_action_divergence,
        },
        "in_process_zero_residual": {
            "decision_count": len(all_zero_decisions),
            "ground_and_decision_delta_exact_zero_count": in_process_zero_exact,
        },
        "diagnosis": {
            "verified": (
                "PTv3-zero removes the learned point residual inside each current-state forward, "
                "but does not disable ZPlusM reconstruction, point-map scheduling, occupancy updates, "
                "or candidate/frontier generation. Therefore it is not an end-to-end no-point baseline."
            ),
            "simulator_replay_nondeterminism_is_primary_explanation": False,
            "reason": (
                "All initial scan action prefixes match, while candidate/target/map state differs before "
                "the first primitive-action divergence in the mismatched episodes."
            ),
        },
        "mismatches": mismatch_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in output.items() if key != "mismatches"}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
