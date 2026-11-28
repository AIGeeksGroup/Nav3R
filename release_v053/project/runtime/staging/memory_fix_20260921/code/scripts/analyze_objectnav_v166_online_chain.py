#!/usr/bin/env python3
"""Audit v166 closed-loop ObjectNav records beyond outcome-only metrics."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable


CONDITIONS = ("baseline", "correct", "coordinate", "ptv3_zero")


def finite(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def quantile(values: Iterable[float], fraction: float) -> float | None:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return None
    index = (len(ordered) - 1) * fraction
    lower = int(math.floor(index))
    upper = int(math.ceil(index))
    if lower == upper:
        return ordered[lower]
    weight = index - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def numeric_summary(values: Iterable[float]) -> dict[str, Any]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "count": len(clean),
        "mean": mean(clean) if clean else None,
        "median": median(clean) if clean else None,
        "p10": quantile(clean, 0.10),
        "p90": quantile(clean, 0.90),
        "min": min(clean) if clean else None,
        "max": max(clean) if clean else None,
    }


def infer_tags(path: Path) -> tuple[str, str, int | None]:
    parts = path.parts
    seed_part = next(part for part in parts if part.startswith("seed") and part[4:].isdigit())
    seed = seed_part[4:]
    seed_index = parts.index(seed_part)
    condition = parts[seed_index + 1]
    fold_part = next(
        (part for part in parts[seed_index + 2 :] if part.startswith("fold")), None
    )
    return seed, condition, int(fold_part[4:]) if fold_part is not None else None


def load_records(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("seed*/*/**/records_*.jsonl")):
        seed, condition, path_fold = infer_tags(path)
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            acceptance = row.get("v166_runtime_acceptance") or {}
            fold = path_fold
            if fold is None:
                fold = int(acceptance.get("external_fold", 0))
            row["_seed"] = seed
            row["_condition"] = condition
            row["_fold"] = fold
            row["_record_path"] = str(path)
            rows.append(row)
    return rows


def runtime_updates(record: dict[str, Any]) -> list[dict[str, Any]]:
    updates: list[dict[str, Any]] = []
    for action in record.get("action_trace", []):
        scan_update = action.get("scan_update")
        if not isinstance(scan_update, dict):
            continue
        runtime = scan_update.get("zplusm_runtime")
        if isinstance(runtime, dict):
            updates.append(runtime)
    return updates


def trajectory_divergence(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    left_actions = [entry.get("action") for entry in left.get("action_trace", [])]
    right_actions = [entry.get("action") for entry in right.get("action_trace", [])]
    common = min(len(left_actions), len(right_actions))
    first = next((index for index in range(common) if left_actions[index] != right_actions[index]), None)
    if first is None and len(left_actions) != len(right_actions):
        first = common
    return {
        "exact": left_actions == right_actions,
        "first_action_divergence_index": first,
        "left_steps": len(left_actions),
        "right_steps": len(right_actions),
    }


def summarize_reconstruction(records: list[dict[str, Any]]) -> dict[str, Any]:
    requested = accepted = rejected = skipped = 0
    error_medians: list[float] = []
    error_p90s: list[float] = []
    trusted_voxels: list[float] = []
    trusted_points: list[float] = []
    cumulative_points: list[float] = []
    rejection_reasons: Counter[str] = Counter()
    for record in records:
        requested += int(record.get("initial_scan_geometry_update_requests") or 0)
        requested += int(record.get("navigation_geometry_update_requests") or 0)
        accepted += int(record.get("initial_scan_successful_point_updates") or 0)
        accepted += int(record.get("navigation_successful_point_updates") or 0)
        rejected += int(record.get("initial_scan_rejected_point_updates") or 0)
        rejected += int(record.get("navigation_rejected_point_updates") or 0)
        skipped += int(record.get("initial_scan_skipped_point_updates") or 0)
        skipped += int(record.get("navigation_skipped_point_updates") or 0)
        # Decision-time snapshots are the quality values actually seen by the
        # policy. Record-level counters above cover every real-time update.
        for decision in record.get("decision_trace", []):
            runtime = decision.get("zplusm_runtime")
            if not isinstance(runtime, dict):
                continue
            reason = runtime.get("zplusm_update_rejected_reason") or decision.get("zplusm_error")
            if reason:
                rejection_reasons[str(reason)] += 1
            for key, target in (
                ("metric_depth_error_median_m", error_medians),
                ("metric_depth_error_p90_m", error_p90s),
                ("ptv3_trusted_voxels", trusted_voxels),
                ("ptv3_trusted_points_before_voxelization", trusted_points),
                ("cumulative_points", cumulative_points),
            ):
                value = finite(runtime.get(key))
                if value is not None:
                    target.append(value)
    denominator = accepted + rejected
    return {
        "update_requested": requested,
        "update_accepted": accepted,
        "update_rejected": rejected,
        "update_skipped": skipped,
        "accepted_over_accepted_plus_rejected": accepted / denominator if denominator else None,
        "accepted_over_requested": accepted / requested if requested else None,
        "counter_balance_requested_minus_accepted_rejected_skipped": requested - accepted - rejected - skipped,
        "metric_depth_error_median_m": numeric_summary(error_medians),
        "metric_depth_error_p90_m": numeric_summary(error_p90s),
        "p90_error_le_0_20_fraction": (
            sum(value <= 0.20 for value in error_p90s) / len(error_p90s) if error_p90s else None
        ),
        "trusted_voxels": numeric_summary(trusted_voxels),
        "trusted_points_before_voxelization": numeric_summary(trusted_points),
        "cumulative_points": numeric_summary(cumulative_points),
        "rejection_reasons": dict(rejection_reasons.most_common()),
    }


def summarize_fusion(records: list[dict[str, Any]]) -> dict[str, Any]:
    coverage: list[float] = []
    ground_delta: list[float] = []
    decision_delta: list[float] = []
    candidate_gate: list[float] = []
    type_gate: list[float] = []
    candidate_scale: list[float] = []
    type_scale: list[float] = []
    coordinate_changed: list[float] = []
    branch_active = point_evidence = coordinate_count = 0
    ground_argmax_changed = decision_argmax_changed = 0
    coordinate_features_exact = True
    coordinate_reencoded = True
    for record in records:
        for decision in record.get("decision_trace", []):
            details = decision.get("details") or {}
            branch_active += bool(details.get("nav3r_point_branch_active"))
            value = finite(details.get("ptv3_candidate_coverage_rate"))
            if value is not None:
                coverage.append(value)
            if details.get("nav3r_ground_argmax_equal") is False:
                ground_argmax_changed += 1
            if details.get("nav3r_decision_argmax_equal") is False:
                decision_argmax_changed += 1
            joint = details.get("v166_joint_action_audit") or {}
            value = finite(joint.get("ground_delta_max_abs"))
            if value is not None:
                ground_delta.append(value)
            value = finite(joint.get("decision_delta_max_abs"))
            if value is not None:
                decision_delta.append(value)
            for key, target in (
                ("candidate_gate_mean", candidate_gate),
                ("type_gate_mean", type_gate),
                ("public_candidate_scale", candidate_scale),
                ("public_type_scale", type_scale),
            ):
                value = finite(joint.get(key))
                if value is not None:
                    target.append(value)
            point_evidence += int(joint.get("point_evidence_candidate_count") or 0)
            control = details.get("pre_ptv3_coordinate_control")
            if isinstance(control, dict):
                coordinate_count += 1
                value = finite(control.get("coordinate_changed_fraction"))
                if value is not None:
                    coordinate_changed.append(value)
                coordinate_features_exact &= bool(control.get("input_feature_tensor_exact"))
                coordinate_reencoded &= bool(control.get("ptv3_reencoded_after_intervention"))
    return {
        "decision_count": sum(len(record.get("decision_trace", [])) for record in records),
        "point_branch_active_decisions": branch_active,
        "candidate_coverage_rate": numeric_summary(coverage),
        "point_evidence_candidate_total": point_evidence,
        "ground_delta_max_abs": numeric_summary(ground_delta),
        "decision_delta_max_abs": numeric_summary(decision_delta),
        "candidate_gate_mean": numeric_summary(candidate_gate),
        "type_gate_mean": numeric_summary(type_gate),
        "public_candidate_scale": numeric_summary(candidate_scale),
        "public_type_scale": numeric_summary(type_scale),
        "ground_argmax_changed_decisions": ground_argmax_changed,
        "decision_argmax_changed_decisions": decision_argmax_changed,
        "coordinate_control_decisions": coordinate_count,
        "coordinate_changed_fraction": numeric_summary(coordinate_changed),
        "coordinate_features_exact": coordinate_features_exact,
        "coordinate_reencoded_after_intervention": coordinate_reencoded,
    }


def outcome(record: dict[str, Any]) -> dict[str, float]:
    return {
        key: float(record[key])
        for key in (
            "success_010m",
            "success_025m",
            "spl_010m",
            "spl_025m",
            "soft_spl",
            "final_dtg_m",
            "collision_per_action_rate",
        )
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    records = load_records(args.root)
    if not records:
        raise RuntimeError("no records found")

    by_key = {
        (row["_seed"], str(row["identity_sha256"]), row["_condition"]): row
        for row in records
    }
    seeds = sorted({row["_seed"] for row in records}, key=int)
    identities = sorted({str(row["identity_sha256"]) for row in records})
    missing = [
        (seed, identity, condition)
        for seed in seeds
        for identity in identities
        for condition in CONDITIONS
        if (seed, identity, condition) not in by_key
    ]

    provenance_failures: list[dict[str, Any]] = []
    goal_coordinate_failures: list[dict[str, Any]] = []
    for row in records:
        tag = {"seed": row["_seed"], "identity": row["identity_sha256"], "condition": row["_condition"]}
        if row.get("official_goal_coordinates_passed_to_policy") or row.get("semantic_scene_descriptor_used_by_policy"):
            goal_coordinate_failures.append(tag)
        if row["_condition"] == "baseline":
            continue
        acceptance = row.get("v166_runtime_acceptance") or {}
        heldout = acceptance.get("heldout_fold_checks_passed")
        heldout_ok = heldout is True or (isinstance(heldout, dict) and all(heldout.values()))
        external_fold_ok = int(acceptance.get("external_fold", -1)) == int(row["_fold"])
        if not heldout_ok or not external_fold_ok or acceptance.get("formal_hm3d_validation_touched"):
            provenance_failures.append({**tag, "fold": row["_fold"], "acceptance": acceptance})

    pair_diagnostics: dict[str, list[dict[str, Any]]] = defaultdict(list)
    per_scene: dict[str, dict[str, Any]] = {}
    for seed in seeds:
        for identity in identities:
            if any((seed, identity, condition) not in by_key for condition in CONDITIONS):
                continue
            baseline = by_key[(seed, identity, "baseline")]
            correct = by_key[(seed, identity, "correct")]
            coordinate = by_key[(seed, identity, "coordinate")]
            zero = by_key[(seed, identity, "ptv3_zero")]
            if trajectory_divergence(baseline, zero)["exact"] is not True:
                provenance_failures.append({"seed": seed, "identity": identity, "reason": "ptv3_zero_trajectory_mismatch"})
            for right_name, right in (("baseline", baseline), ("coordinate", coordinate)):
                divergence = trajectory_divergence(correct, right)
                pair_diagnostics[f"correct_vs_{right_name}"].append(
                    {"seed": seed, "identity": identity, **divergence}
                )
            scene = str(correct["scene_id"])
            slot = per_scene.setdefault(scene, {"object_category": correct["object_category"], "pairs": []})
            slot["pairs"].append(
                {
                    "seed": seed,
                    "correct_minus_baseline": {
                        key: outcome(correct)[key] - outcome(baseline)[key] for key in outcome(correct)
                    },
                    "correct_minus_coordinate": {
                        key: outcome(correct)[key] - outcome(coordinate)[key] for key in outcome(correct)
                    },
                }
            )

    divergence_summary = {}
    for comparison, rows in pair_diagnostics.items():
        indices = [row["first_action_divergence_index"] for row in rows if row["first_action_divergence_index"] is not None]
        divergence_summary[comparison] = {
            "pair_count": len(rows),
            "exact_trajectory_count": sum(bool(row["exact"]) for row in rows),
            "diverged_pair_count": sum(not bool(row["exact"]) for row in rows),
            "first_action_divergence_index": numeric_summary(indices),
        }

    report = {
        "schema": "nav3r-objectnav-v166-online-chain-audit/v1",
        "status": "passed" if not missing and not provenance_failures and not goal_coordinate_failures else "failed",
        "record_count": len(records),
        "seeds": seeds,
        "episode_identity_count": len(identities),
        "conditions": list(CONDITIONS),
        "missing_pairs": missing,
        "provenance_failures": provenance_failures,
        "goal_coordinate_or_semantic_leak_failures": goal_coordinate_failures,
        "ptv3_zero_all_trajectories_exact_baseline": not any(
            item.get("reason") == "ptv3_zero_trajectory_mismatch" for item in provenance_failures
        ),
        "reconstruction_by_condition": {
            condition: summarize_reconstruction([row for row in records if row["_condition"] == condition])
            for condition in CONDITIONS
        },
        "fusion_by_condition": {
            condition: summarize_fusion([row for row in records if row["_condition"] == condition])
            for condition in CONDITIONS
        },
        "reconstruction_by_seed_condition": {
            seed: {
                condition: summarize_reconstruction(
                    [
                        row for row in records
                        if row["_seed"] == seed and row["_condition"] == condition
                    ]
                )
                for condition in CONDITIONS
            }
            for seed in seeds
        },
        "fusion_by_seed_condition": {
            seed: {
                condition: summarize_fusion(
                    [
                        row for row in records
                        if row["_seed"] == seed and row["_condition"] == condition
                    ]
                )
                for condition in CONDITIONS
            }
            for seed in seeds
        },
        "trajectory_divergence": divergence_summary,
        "per_scene": per_scene,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in (
        "status", "record_count", "episode_identity_count", "missing_pairs",
        "provenance_failures", "goal_coordinate_or_semantic_leak_failures",
        "ptv3_zero_all_trajectories_exact_baseline", "trajectory_divergence",
    )}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
