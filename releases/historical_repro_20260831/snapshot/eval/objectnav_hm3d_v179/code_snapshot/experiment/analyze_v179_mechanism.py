#!/usr/bin/env python3
"""Mechanism audit for the frozen v179 66-episode ObjectNav retest.

This script does not select models or thresholds.  It explains how often the
frozen point branch actually changes a closed-loop trajectory and whether those
changes rescue or harm the paired MTU3D baseline.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


SEEDS = (42, 123, 777)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(directory: Path, policy: str) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    rows: dict[str, dict[str, Any]] = {}
    hashes: dict[str, str] = {}
    for path in sorted(directory.glob("records_*.jsonl")):
        hashes[path.name] = sha256_file(path)
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("policy") != policy or row.get("status") != "complete":
                raise RuntimeError(f"invalid row at {path}:{line_number}")
            identity = str(row["identity_sha256"])
            if identity in rows:
                raise RuntimeError(f"duplicate identity: {identity}")
            rows[identity] = row
    return rows, hashes


def percentile(values: list[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = int(fraction * (len(ordered) - 1))
    return float(ordered[index])


def success(
    row: dict[str, Any], threshold: float, *, require_stop: bool
) -> int:
    inside = float(row["final_dtg_m"]) <= threshold
    return int(inside and (bool(row.get("stop_called")) or not require_stop))


def action_signature(item: dict[str, Any]) -> tuple[Any, ...]:
    return (
        item.get("action"),
        item.get("phase"),
        item.get("decision_index"),
        item.get("target_kind"),
    )


def first_action_divergence(
    baseline: dict[str, Any], treatment: dict[str, Any]
) -> tuple[int, int | None] | None:
    left = baseline.get("action_trace") or []
    right = treatment.get("action_trace") or []
    shared = min(len(left), len(right))
    for index in range(shared):
        if action_signature(left[index]) != action_signature(right[index]):
            decision = right[index].get("decision_index", left[index].get("decision_index"))
            return index, None if decision is None else int(decision)
    if len(left) != len(right):
        item = right[shared] if shared < len(right) else left[shared]
        decision = item.get("decision_index")
        return shared, None if decision is None else int(decision)
    return None


def audit_seed(
    baseline: dict[str, dict[str, Any]],
    treatment: dict[str, dict[str, Any]],
    audit_path: Path,
) -> tuple[dict[str, Any], set[str]]:
    if set(treatment) != set(baseline):
        raise RuntimeError("paired identities do not match")
    decisions = [decision for row in treatment.values() for decision in row.get("decision_trace", [])]
    details = [decision.get("details") or {} for decision in decisions]
    divergent: list[dict[str, Any]] = []
    for identity in sorted(baseline):
        base = baseline[identity]
        point = treatment[identity]
        first = first_action_divergence(base, point)
        if first is None:
            continue
        delta = float(point["final_dtg_m"]) - float(base["final_dtg_m"])
        divergent.append(
            {
                "identity_sha256": identity,
                "scene_id": str(point["scene_id"]),
                "object_category": str(point["object_category"]),
                "first_action_step": first[0],
                "first_decision_index": first[1],
                "final_dtg_treatment_minus_baseline_m": delta,
                "baseline_success_010m": success(
                    base, 0.10, require_stop=True
                ),
                "treatment_success_010m": success(
                    point, 0.10, require_stop=True
                ),
                "baseline_success_025m": success(
                    base, 0.25, require_stop=False
                ),
                "treatment_success_025m": success(
                    point, 0.25, require_stop=False
                ),
            }
        )

    follower_rows: list[dict[str, Any]] = []
    for row in treatment.values():
        for decision in row.get("decision_trace", []):
            value = decision.get("follower_endpoint_error_m")
            if value is None:
                continue
            follower_rows.append(
                {
                    "identity_sha256": str(row["identity_sha256"]),
                    "scene_id": str(row["scene_id"]),
                    "episode_id": str(row["episode_id"]),
                    "object_category": str(row["object_category"]),
                    "termination_reason": row.get("termination_reason"),
                    "decision_index": int(decision["decision_index"]),
                    "follower_endpoint_error_m": float(value),
                    "follower_actions_planned": int(decision.get("follower_actions_planned") or 0),
                    "follower_actions_executed": int(decision.get("follower_actions_executed") or 0),
                    "follower_error": decision.get("follower_error"),
                }
            )
    maximum_endpoint = max(follower_rows, key=lambda item: item["follower_endpoint_error_m"])
    maximum_endpoint["budget_truncated"] = bool(
        maximum_endpoint["follower_actions_executed"]
        < maximum_endpoint["follower_actions_planned"]
        and maximum_endpoint["termination_reason"] == "max_steps"
        and maximum_endpoint["follower_error"] is None
    )

    trusted_voxels = [
        float((decision.get("zplusm_runtime") or {}).get("ptv3_trusted_voxels"))
        for decision in decisions
        if (decision.get("zplusm_runtime") or {}).get("ptv3_trusted_voxels") is not None
    ]
    ground_deltas = [float(item.get("nav3r_ground_max_abs_delta") or 0.0) for item in details]
    changed = [
        decision
        for decision in decisions
        if (decision.get("details") or {}).get("nav3r_ground_argmax_equal") is False
    ]
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    accepted = int(audit["totals"]["accepted_point_updates"])
    rejected = int(audit["totals"]["rejected_point_updates"])
    direction = {
        "improved": sum(item["final_dtg_treatment_minus_baseline_m"] < -1.0e-9 for item in divergent),
        "tied": sum(abs(item["final_dtg_treatment_minus_baseline_m"]) <= 1.0e-9 for item in divergent),
        "harmed": sum(item["final_dtg_treatment_minus_baseline_m"] > 1.0e-9 for item in divergent),
    }
    result = {
        "episode_count": len(treatment),
        "decision_count": len(decisions),
        "object_decision_count": sum(bool(decision.get("is_object_target")) for decision in decisions),
        "frontier_decision_count": sum(not bool(decision.get("is_object_target")) for decision in decisions),
        "point_branch_active_decision_count": sum(
            bool(item.get("nav3r_point_branch_active")) for item in details
        ),
        "decision_argmax_changed_count": sum(
            item.get("nav3r_decision_argmax_equal") is False for item in details
        ),
        "global_ground_argmax_changed_count": len(changed),
        "global_ground_argmax_changed_on_object_decision_count": sum(
            bool(decision.get("is_object_target")) for decision in changed
        ),
        "global_ground_argmax_changed_on_frontier_decision_count": sum(
            not bool(decision.get("is_object_target")) for decision in changed
        ),
        "ground_residual_max_abs_delta": {
            "median": percentile(ground_deltas, 0.50),
            "p90": percentile(ground_deltas, 0.90),
            "maximum": percentile(ground_deltas, 1.00),
        },
        "trajectory_divergence": {
            "diverged_episode_count": len(divergent),
            "unchanged_episode_count": len(treatment) - len(divergent),
            "first_decision_histogram": dict(
                sorted(Counter(str(item["first_decision_index"]) for item in divergent).items())
            ),
            "final_dtg_direction_on_diverged_episodes": direction,
            "rows": divergent,
        },
        "point_updates": {
            "accepted": accepted,
            "rejected": rejected,
            "acceptance_rate": accepted / max(accepted + rejected, 1),
            "decision_updates_accepted": sum(
                (decision.get("zplusm_runtime") or {}).get("zplusm_update_accepted") is True
                for decision in decisions
            ),
        },
        "trusted_voxel_count": {
            "minimum": percentile(trusted_voxels, 0.00),
            "p10": percentile(trusted_voxels, 0.10),
            "median": percentile(trusted_voxels, 0.50),
            "p90": percentile(trusted_voxels, 0.90),
            "maximum": percentile(trusted_voxels, 1.00),
        },
        "maximum_follower_endpoint_error": maximum_endpoint,
        "follower_failure_count": int(audit["totals"]["follower_failures"]),
        "zplusm_error_count": sum(
            decision.get("zplusm_error") is not None for decision in decisions
        ),
        "goal_coordinates_passed_to_policy_any": any(
            bool(row.get("policy_receives_goal_coordinates")) for row in treatment.values()
        ),
    }
    return result, {item["identity_sha256"] for item in divergent}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment-root", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    root = args.experiment_root
    output = args.output or root / "v179_large66_mechanism_audit.json"

    baseline, baseline_hashes = load_records(root / "baseline", "mtu3d_baseline")
    if len(baseline) != 66:
        raise RuntimeError(f"expected 66 baseline records, got {len(baseline)}")
    per_seed: dict[str, Any] = {}
    record_hashes: dict[str, Any] = {"baseline": baseline_hashes}
    divergent_sets: dict[str, set[str]] = {}
    for seed in SEEDS:
        treatment, hashes = load_records(root / f"nav_seed{seed}", "nav3r_zplusm_mtu3d")
        result, divergent = audit_seed(
            baseline,
            treatment,
            root / f"nav_seed{seed}" / "audit_v179.json",
        )
        per_seed[f"seed{seed}"] = result
        record_hashes[f"seed{seed}"] = hashes
        divergent_sets[f"seed{seed}"] = divergent

    keys = sorted(divergent_sets)
    overlap: dict[str, Any] = {
        "union_episode_count": len(set().union(*divergent_sets.values())),
        "intersection_all_three_episode_count": len(set.intersection(*divergent_sets.values())),
    }
    for left_index, left in enumerate(keys):
        for right in keys[left_index + 1 :]:
            intersection = divergent_sets[left] & divergent_sets[right]
            union = divergent_sets[left] | divergent_sets[right]
            overlap[f"{left}_{right}"] = {
                "intersection_episode_count": len(intersection),
                "union_episode_count": len(union),
                "jaccard": len(intersection) / max(len(union), 1),
            }

    payload = {
        "schema": "nav3r-v179-large66-mechanism-audit/v1",
        "status": "complete",
        "selection_sha256": sha256_file(root / "selection.json"),
        "record_file_sha256": record_hashes,
        "per_seed": per_seed,
        "cross_seed_trajectory_divergence_overlap": overlap,
        "interpretation": {
            "same_action_prefix_is_same_state": True,
            "after_first_action_divergence_is_closed_loop_outcome_not_same_state_counterfactual": True,
            "ground_argmax_audit_is_global_over_all_candidates_not_active_class_only": True,
        },
    }
    output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": "complete", "output": str(output)}, sort_keys=True))


if __name__ == "__main__":
    main()
