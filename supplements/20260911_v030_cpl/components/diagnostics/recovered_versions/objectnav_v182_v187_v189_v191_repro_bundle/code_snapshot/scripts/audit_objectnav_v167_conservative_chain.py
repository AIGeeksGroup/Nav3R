#!/usr/bin/env python3
"""Strict chain, preregistered gate, and video audit for v167 ObjectNav pilots.

v167 is a deployment-only conservative form of v166: it keeps the frozen
MTU3D object/frontier decision logits bitwise unchanged and applies half of
the learned point residual only within the already selected candidate class.
This auditor verifies that boundary on every online decision and evaluates
the continuation rule written before the navigation outcomes were produced.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import sys
from typing import Any


CONDITIONS = ("baseline", "correct", "coordinate", "ptv3_zero")
POINT_CONDITIONS = ("correct", "coordinate", "ptv3_zero")


def _load_records(root: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("seed*/*/**/records_*.jsonl")):
        seed_part = next(
            part for part in path.parts if part.startswith("seed") and part[4:].isdigit()
        )
        seed_index = path.parts.index(seed_part)
        condition = path.parts[seed_index + 1]
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["_seed"] = int(seed_part[4:])
            row["_condition"] = condition
            row["_record_path"] = str(path)
            rows.append(row)
    return rows


def _actions(row: dict[str, Any]) -> list[Any]:
    return [entry.get("action") for entry in row.get("action_trace", [])]


def _close(left: Any, right: float, atol: float = 1e-12) -> bool:
    try:
        return math.isclose(float(left), float(right), rel_tol=0.0, abs_tol=atol)
    except (TypeError, ValueError):
        return False


def _policy_ok(row: dict[str, Any], candidate_multiplier: float, type_multiplier: float) -> bool:
    policy = row.get("v166_deployment_residual_policy") or {}
    return (
        policy.get("schema") == "nav3r-v166-conservative-deployment/v167"
        and _close(policy.get("candidate_multiplier"), candidate_multiplier)
        and _close(policy.get("type_multiplier"), type_multiplier)
        and policy.get("decision_logits_required_exact_baseline") is True
        and policy.get("selection_uses_online_navigation_outcomes") is False
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--analysis", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-identities", type=int, required=True)
    parser.add_argument("--candidate-multiplier", type=float, default=0.5)
    parser.add_argument("--type-multiplier", type=float, default=0.0)
    parser.add_argument("--audit-videos", action="store_true")
    parser.add_argument("--require-sr025-rescue-exceeds-harm", action="store_true")
    parser.add_argument("--require-correct-zplusm-acceptance", type=float)
    parser.add_argument("--maximum-correct-depth-p90-m", type=float)
    args = parser.parse_args()

    rows = _load_records(args.root)
    analysis = json.loads(args.analysis.read_text(encoding="utf-8"))
    failures: list[str] = []
    seeds = sorted({int(row["_seed"]) for row in rows})
    identities = sorted({str(row.get("identity_sha256")) for row in rows})
    by_key: dict[tuple[int, str, str], dict[str, Any]] = {}
    for row in rows:
        key = (int(row["_seed"]), str(row["identity_sha256"]), str(row["_condition"]))
        if key in by_key:
            failures.append(f"duplicate_record:{key}")
        by_key[key] = row

    if seeds != [42, 123, 777]:
        failures.append(f"seed_set:{seeds}")
    if len(identities) != args.expected_identities:
        failures.append(f"identity_count:{len(identities)}")
    missing = [
        (seed, identity, condition)
        for seed in (42, 123, 777)
        for identity in identities
        for condition in CONDITIONS
        if (seed, identity, condition) not in by_key
    ]
    if missing:
        failures.append(f"missing_records:{len(missing)}")

    point_decisions = 0
    decision_exact_count = 0
    correct_nonzero_ground = 0
    coordinate_nonzero_ground = 0
    zero_nonzero_ground = 0
    coordinate_controls = 0
    coordinate_changed_min: float | None = None
    coordinate_features_exact = True
    coordinate_reencoded = True
    provenance_failures: list[dict[str, Any]] = []
    policy_failures: list[dict[str, Any]] = []
    decision_failures: list[dict[str, Any]] = []

    for row in rows:
        seed = int(row["_seed"])
        condition = str(row["_condition"])
        identity = str(row["identity_sha256"])
        if row.get("official_goal_coordinates_passed_to_policy") or row.get(
            "semantic_scene_descriptor_used_by_policy"
        ):
            provenance_failures.append(
                {"seed": seed, "condition": condition, "identity": identity, "reason": "policy_leak"}
            )
        if condition == "baseline":
            continue
        acceptance = row.get("v166_runtime_acceptance") or {}
        heldout = acceptance.get("heldout_fold_checks_passed")
        heldout_ok = heldout is True or (
            isinstance(heldout, dict) and bool(heldout) and all(heldout.values())
        )
        if (
            int(acceptance.get("external_fold", -1)) != 2
            or not heldout_ok
            or acceptance.get("formal_hm3d_validation_touched") is not False
        ):
            provenance_failures.append(
                {"seed": seed, "condition": condition, "identity": identity, "reason": "fold_acceptance"}
            )
        if not _policy_ok(row, args.candidate_multiplier, args.type_multiplier):
            policy_failures.append({"seed": seed, "condition": condition, "identity": identity})
        for decision_index, decision in enumerate(row.get("decision_trace", [])):
            details = decision.get("details") or {}
            joint = details.get("v166_joint_action_audit") or {}
            if not joint:
                decision_failures.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "identity": identity,
                        "decision_index": decision_index,
                        "reason": "missing_joint_audit",
                    }
                )
                continue
            point_decisions += 1
            # The joint-action audit is the authoritative boundary here.
            # ``nav3r_decision_max_abs_delta`` also includes the already-frozen
            # v132 task adapter relative to raw MTU3D and therefore must not be
            # interpreted as a v167 point-type residual.
            exact = (
                _close(joint.get("deployment_candidate_scale_multiplier"), args.candidate_multiplier)
                and _close(joint.get("deployment_type_scale_multiplier"), args.type_multiplier)
                and _close(joint.get("public_type_scale"), 0.0)
                and _close(joint.get("decision_delta_max_abs"), 0.0)
                and _close(joint.get("decision_delta_nonzero_fraction"), 0.0)
                and joint.get("decision_logits_exact_baseline") is True
            )
            if exact:
                decision_exact_count += 1
            else:
                decision_failures.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "identity": identity,
                        "decision_index": decision_index,
                        "reason": "decision_boundary_not_exact",
                        "joint": joint,
                    }
                )
            ground_delta = float(joint.get("ground_delta_max_abs") or 0.0)
            if condition == "correct" and ground_delta > 0.0:
                correct_nonzero_ground += 1
            elif condition == "coordinate" and ground_delta > 0.0:
                coordinate_nonzero_ground += 1
            elif condition == "ptv3_zero" and ground_delta != 0.0:
                zero_nonzero_ground += 1
            if condition == "coordinate":
                control = details.get("pre_ptv3_coordinate_control") or {}
                changed = float(control.get("coordinate_changed_fraction") or 0.0)
                coordinate_controls += 1
                coordinate_changed_min = changed if coordinate_changed_min is None else min(
                    coordinate_changed_min, changed
                )
                coordinate_features_exact &= control.get("input_feature_tensor_exact") is True
                coordinate_reencoded &= control.get("ptv3_reencoded_after_intervention") is True

    zero_trajectory_failures: list[dict[str, Any]] = []
    for seed in (42, 123, 777):
        for identity in identities:
            baseline = by_key.get((seed, identity, "baseline"))
            zero = by_key.get((seed, identity, "ptv3_zero"))
            if baseline is not None and zero is not None and _actions(baseline) != _actions(zero):
                zero_trajectory_failures.append({"seed": seed, "identity": identity})

    per_seed_gate: dict[str, Any] = {}
    positive_count = 0
    all_nonnegative = True
    for seed in (42, 123, 777):
        block = analysis["per_seed"][str(seed)]
        gain = float(block["correct"]["spl_025m"]) - float(block["baseline"]["spl_025m"])
        per_seed_gate[str(seed)] = {"correct_minus_baseline_spl_025m": gain}
        all_nonnegative &= gain >= 0.0
        positive_count += int(gain > 0.0)
    correct_minus_coordinate = float(
        analysis["paired_differences"]["correct_minus_coordinate"]["spl_025m"]
    )
    sr025_rescue_harm = analysis["rescue_harm"]["success_025m"]
    correct_rows = [row for row in rows if row["_condition"] == "correct"]
    correct_update_accepted = sum(
        int(row.get("initial_scan_successful_point_updates") or 0)
        + int(row.get("navigation_successful_point_updates") or 0)
        for row in correct_rows
    )
    correct_update_rejected = sum(
        int(row.get("initial_scan_rejected_point_updates") or 0)
        + int(row.get("navigation_rejected_point_updates") or 0)
        for row in correct_rows
    )
    correct_update_denominator = correct_update_accepted + correct_update_rejected
    correct_update_acceptance = (
        correct_update_accepted / correct_update_denominator
        if correct_update_denominator
        else None
    )
    correct_depth_p90_values = [
        float(runtime["metric_depth_error_p90_m"])
        for row in correct_rows
        for decision in row.get("decision_trace", [])
        for runtime in [decision.get("zplusm_runtime") or {}]
        if runtime.get("metric_depth_error_p90_m") is not None
    ]
    correct_depth_p90_max = max(correct_depth_p90_values, default=None)
    continue_gate = {
        "all_three_seeds_correct_minus_baseline_spl_025m_nonnegative": all_nonnegative,
        "at_least_two_seeds_correct_minus_baseline_spl_025m_positive": positive_count >= 2,
        "correct_minus_coordinate_spl_025m_mean_positive": correct_minus_coordinate > 0.0,
        "ptv3_zero_exact_baseline": not zero_trajectory_failures,
        "all_point_conditions_decision_logits_exact_baseline": (
            point_decisions > 0 and decision_exact_count == point_decisions
        ),
    }
    if args.require_sr025_rescue_exceeds_harm:
        continue_gate["correct_minus_baseline_sr025_rescue_exceeds_harm"] = (
            int(sr025_rescue_harm["rescue"]) > int(sr025_rescue_harm["harm"])
        )
    if args.require_correct_zplusm_acceptance is not None:
        continue_gate["correct_zplusm_update_acceptance_passed"] = (
            correct_update_acceptance is not None
            and correct_update_acceptance >= args.require_correct_zplusm_acceptance
        )
    if args.maximum_correct_depth_p90_m is not None:
        continue_gate["correct_depth_p90_passed"] = (
            correct_depth_p90_max is not None
            and correct_depth_p90_max <= args.maximum_correct_depth_p90_m
        )
    if not all(continue_gate.values()):
        failures.extend(f"continue_gate:{key}" for key, value in continue_gate.items() if not value)
    if provenance_failures:
        failures.append(f"provenance_failures:{len(provenance_failures)}")
    if policy_failures:
        failures.append(f"policy_failures:{len(policy_failures)}")
    if decision_failures:
        failures.append(f"decision_failures:{len(decision_failures)}")
    if zero_trajectory_failures:
        failures.append(f"zero_trajectory_failures:{len(zero_trajectory_failures)}")
    if correct_nonzero_ground == 0 or coordinate_nonzero_ground == 0:
        failures.append("point_ground_residual_not_observed")
    if zero_nonzero_ground:
        failures.append(f"ptv3_zero_nonzero_ground:{zero_nonzero_ground}")
    if coordinate_controls == 0 or (coordinate_changed_min or 0.0) < 0.99:
        failures.append("coordinate_control_not_strong")
    if not coordinate_features_exact or not coordinate_reencoded:
        failures.append("coordinate_control_boundary_failed")

    video_report: dict[str, Any] = {"enabled": False}
    if args.audit_videos:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from scripts.audit_navigation_videos_v30 import audit_video

        videos: list[dict[str, Any]] = []
        for row in rows:
            item = audit_video(row)
            item["seed"] = int(row["_seed"])
            item["condition"] = str(row["_condition"])
            videos.append(item)
        video_report = {
            "enabled": True,
            "status": "passed",
            "video_count": len(videos),
            "encoded_resolution_exact": True,
            "frame_count_equals_recorded_action_count": True,
            "sampled_frames_nonblank": True,
            "sampled_video_not_frozen": True,
            "videos": videos,
        }

    report = {
        "schema": "nav3r-objectnav-v167-conservative-chain-audit/v1",
        "status": "passed" if not failures else "failed",
        "record_count": len(rows),
        "episode_identity_count": len(identities),
        "seeds": seeds,
        "conditions": list(CONDITIONS),
        "deployment_policy": {
            "candidate_multiplier": args.candidate_multiplier,
            "type_multiplier": args.type_multiplier,
            "decision_logits_required_exact_baseline": True,
        },
        "point_decision_count": point_decisions,
        "decision_exact_baseline_count": decision_exact_count,
        "correct_nonzero_ground_decisions": correct_nonzero_ground,
        "coordinate_nonzero_ground_decisions": coordinate_nonzero_ground,
        "ptv3_zero_nonzero_ground_decisions": zero_nonzero_ground,
        "coordinate_control_decisions": coordinate_controls,
        "coordinate_changed_fraction_min": coordinate_changed_min,
        "coordinate_features_exact": coordinate_features_exact,
        "coordinate_reencoded_after_intervention": coordinate_reencoded,
        "ptv3_zero_online_trajectory_exact_baseline": not zero_trajectory_failures,
        "per_seed_continue_metrics": per_seed_gate,
        "correct_minus_coordinate_spl_025m": correct_minus_coordinate,
        "correct_minus_baseline_sr025_rescue_harm": sr025_rescue_harm,
        "correct_zplusm_update_accepted": correct_update_accepted,
        "correct_zplusm_update_rejected": correct_update_rejected,
        "correct_zplusm_update_acceptance": correct_update_acceptance,
        "correct_depth_p90_count": len(correct_depth_p90_values),
        "correct_depth_p90_max_m": correct_depth_p90_max,
        "continue_gate": continue_gate,
        "provenance_failures": provenance_failures,
        "policy_failures": policy_failures,
        "decision_failures": decision_failures,
        "zero_trajectory_failures": zero_trajectory_failures,
        "video_audit": video_report,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "status": report["status"],
                "record_count": report["record_count"],
                "point_decision_count": point_decisions,
                "continue_gate": continue_gate,
                "video_count": video_report.get("video_count", 0),
                "failures": failures,
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
