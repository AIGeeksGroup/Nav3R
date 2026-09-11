#!/usr/bin/env python3
"""Fail-closed architecture/data/control audit for the two-episode cpl smoke."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


CONDITIONS = (
    "baseline", "correct", "coordinate", "raw_rgbd", "ptv3_zero",
    "semantic_zero", "semantic_shuffle", "wrong_scene_1", "wrong_scene_2",
    "wrong_scene_3",
)
MODES = {
    "baseline": "none",
    "correct": "none",
    "coordinate": "pre_ptv3_axis_scramble",
    "raw_rgbd": "raw_rgbd_ptv3",
    "ptv3_zero": "ptv3_backbone_zero",
    "semantic_zero": "semantic_zero",
    "semantic_shuffle": "semantic_shuffle",
    "wrong_scene_1": "wrong_scene_1",
    "wrong_scene_2": "wrong_scene_2",
    "wrong_scene_3": "wrong_scene_3",
}
METRICS = (
    "success_010m", "spl_010m", "success_025m", "spl_025m", "soft_spl",
    "final_dtg_m", "collision_per_action_rate", "path_length_m", "steps",
)
ADAPTER_SHA = "39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b"
TASK_SHA = "ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45"


def read_condition(root: Path, condition: str) -> dict[str, dict[str, Any]]:
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted((root / condition).rglob("records_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row["identity_sha256"])
            if identity in rows:
                raise RuntimeError(f"duplicate {condition} identity {identity}")
            rows[identity] = row
    return rows


def actions(row: dict[str, Any]) -> list[str]:
    output = []
    for item in row.get("action_trace") or []:
        if "action" in item:
            output.append(str(item["action"]).strip().upper())
        elif "action_id" in item:
            output.append(f"ID:{int(item['action_id'])}")
        else:
            raise RuntimeError("action trace entry lacks action/action_id")
    return output


def point_decision_audit(rows: dict[str, dict[str, Any]]) -> dict[str, Any]:
    total = active = abstained = exact = independent = 0
    for row in rows.values():
        for decision in row.get("decision_trace") or []:
            details = decision.get("details") or {}
            safety = details.get("v183_active_class_safe_audit") or {}
            total += 1
            if details.get("nav3r_point_branch_active") is True:
                active += 1
                exact += int(safety.get("decision_logits_exact_frozen_baseline") is True)
                independent += int(
                    safety.get("goal_coordinates_used") is False
                    and safety.get("teacher_labels_used") is False
                    and safety.get("navigation_outcomes_used") is False
                )
            else:
                abstained += 1
                exact += int(
                    details.get("nav3r_no_point_baseline_abstention") is True
                    and details.get("nav3r_no_point_exact_baseline_code_path") is True
                )
                independent += int(
                    details.get("nav3r_no_point_goal_coordinates_used") is False
                    and details.get("nav3r_no_point_teacher_labels_used") is False
                    and details.get("nav3r_no_point_navigation_outcomes_used") is False
                )
    return {
        "decisions": total,
        "point_active_decisions": active,
        "no_point_baseline_abstentions": abstained,
        "decision_logits_exact": exact,
        "target_independent": independent,
        "passed": total > 0 and exact == total and independent == total,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--ptv3-zero-baseline-root",
        type=Path,
        help="Optional same-device root containing a separately audited baseline condition.",
    )
    parser.add_argument(
        "--zero-gate",
        choices=("independent_replay", "same_state"),
        default="independent_replay",
        help=(
            "Hard PTv3-zero gate. The default preserves the original v1 replay "
            "audit; same_state requires exact zero residuals and argmax identity "
            "inside each shared candidate-state forward while retaining independent "
            "rollout equality as a reported diagnostic."
        ),
    )
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    expected = {str(row["identity_sha256"]) for row in selection["episodes"]}
    if len(expected) != 2 or int(selection.get("unique_scene_count", -1)) != 2:
        raise RuntimeError("smoke selection must contain two identities/two scenes")
    indexed = {condition: read_condition(args.root, condition) for condition in CONDITIONS}

    condition_audits: dict[str, Any] = {}
    passed = True
    for condition, rows in indexed.items():
        identity_exact = set(rows) == expected and len(rows) == 2
        complete = all(row.get("status") == "complete" for row in rows.values())
        policy = "mtu3d_baseline" if condition == "baseline" else "nav3r_zplusm_mtu3d"
        policy_exact = all(row.get("policy") == policy for row in rows.values())
        mode_exact = all(row.get("candidate_local_control_mode") == MODES[condition] for row in rows.values())
        task_exact = all(row.get("shared_task_adapter_checkpoint_sha256") == TASK_SHA for row in rows.values())
        videos = [Path(str(row.get("video", ""))) for row in rows.values()]
        videos_exist = len(videos) == 2 and all(path.is_file() and path.stat().st_size > 0 for path in videos)
        audit: dict[str, Any] = {
            "identity_exact": identity_exact,
            "complete": complete,
            "policy_exact": policy_exact,
            "mode_exact": mode_exact,
            "task_adapter_exact": task_exact,
            "videos_exist": videos_exist,
        }
        if condition != "baseline":
            audit["point_adapter_exact"] = all(
                row.get("point_adapter_checkpoint_sha256") == ADAPTER_SHA
                for row in rows.values()
            )
            audit["decision_contract"] = point_decision_audit(rows)
        audit["passed"] = all(
            value is True
            for key, value in audit.items()
            if key not in {"decision_contract", "passed"}
        ) and (condition == "baseline" or audit["decision_contract"]["passed"])
        condition_audits[condition] = audit
        passed = passed and audit["passed"]

    baseline = (
        read_condition(args.ptv3_zero_baseline_root, "baseline")
        if args.ptv3_zero_baseline_root is not None
        else indexed["baseline"]
    )
    baseline_reference_audit = {
        "source": (
            str(args.ptv3_zero_baseline_root)
            if args.ptv3_zero_baseline_root is not None
            else str(args.root)
        ),
        "same_device_reference_requested": args.ptv3_zero_baseline_root is not None,
        "identity_exact": set(baseline) == expected and len(baseline) == 2,
        "complete": all(row.get("status") == "complete" for row in baseline.values()),
        "policy_exact": all(row.get("policy") == "mtu3d_baseline" for row in baseline.values()),
        "mode_exact": all(row.get("candidate_local_control_mode") == "none" for row in baseline.values()),
        "task_adapter_exact": all(
            row.get("shared_task_adapter_checkpoint_sha256") == TASK_SHA
            for row in baseline.values()
        ),
    }
    baseline_reference_audit["passed"] = all(
        value is True
        for key, value in baseline_reference_audit.items()
        if key not in {"source", "same_device_reference_requested", "passed"}
    )
    passed = passed and baseline_reference_audit["passed"]
    zero = indexed["ptv3_zero"]
    exact_actions = sum(actions(zero[i]) == actions(baseline[i]) for i in expected)
    exact_metrics = sum(
        all(float(zero[i][metric]) == float(baseline[i][metric]) for metric in METRICS)
        for i in expected
    )
    zero_decisions = [
        decision
        for row in zero.values()
        for decision in (row.get("decision_trace") or [])
    ]
    zero_ground = sum(
        float((decision.get("details") or {}).get("nav3r_ground_max_abs_delta", -1.0)) == 0.0
        for decision in zero_decisions
    )
    zero_decision = sum(
        float((decision.get("details") or {}).get("nav3r_decision_max_abs_delta", -1.0)) == 0.0
        for decision in zero_decisions
    )
    zero_ground_argmax = sum(
        (decision.get("details") or {}).get("nav3r_ground_argmax_equal") is True
        for decision in zero_decisions
    )
    zero_decision_argmax = sum(
        (decision.get("details") or {}).get("nav3r_decision_argmax_equal") is True
        for decision in zero_decisions
    )
    independent_replay_passed = (
        exact_actions == 2 and exact_metrics == 2 and len(zero_decisions) > 0
        and zero_ground == len(zero_decisions) and zero_decision == len(zero_decisions)
    )
    same_state_passed = (
        len(zero_decisions) > 0
        and zero_ground == len(zero_decisions)
        and zero_decision == len(zero_decisions)
        and zero_ground_argmax == len(zero_decisions)
        and zero_decision_argmax == len(zero_decisions)
        and condition_audits["ptv3_zero"]["decision_contract"]["passed"] is True
    )
    zero_passed = (
        independent_replay_passed
        if args.zero_gate == "independent_replay"
        else same_state_passed
    )

    coordinate_controls = [
        (decision.get("details") or {}).get("pre_ptv3_coordinate_control")
        for row in indexed["coordinate"].values()
        for decision in (row.get("decision_trace") or [])
        if (decision.get("details") or {}).get("pre_ptv3_coordinate_control")
    ]
    coordinate_passed = bool(coordinate_controls) and all(
        item.get("mode") == "pre_ptv3_axis_scramble"
        and float(item.get("coordinate_changed_fraction", 0.0)) >= 0.99
        and item.get("input_feature_tensor_exact") is True
        and item.get("batch_tensor_exact") is True
        and item.get("ptv3_reencoded_after_intervention") is True
        and item.get("goal_coordinates_used") is False
        and item.get("navigation_outcomes_used") is False
        for item in coordinate_controls
    )

    wrong_audits: dict[str, Any] = {}
    for replica in (1, 2, 3):
        label = f"wrong_scene_{replica}"
        controls = [
            (decision.get("details") or {}).get("wrong_scene_control")
            for row in indexed[label].values()
            for decision in (row.get("decision_trace") or [])
            if (decision.get("details") or {}).get("wrong_scene_control")
        ]
        ok = bool(controls) and all(
            item.get("schema") == "nav3r-online-wrong-scene-control/v30"
            and int(item.get("replica", -1)) == replica
            and item.get("source_split") == "train"
            and item.get("same_scene") is False
            and item.get("selection_uses_navigation_outcomes") is False
            and item.get("goal_coordinates_loaded") is False
            and item.get("per_candidate_point_counts_exactly_matched") is True
            and item.get("per_candidate_semantic_counts_exactly_matched") is True
            for item in controls
        )
        wrong_audits[label] = {"decision_count": len(controls), "passed": ok}
        passed = passed and ok

    passed = passed and zero_passed and coordinate_passed
    payload = {
        "schema": "nav3r-objectnav-v187-v189-v191-cpl-smoke-audit/v2",
        "status": "passed" if passed else "failed",
        "condition_audits": condition_audits,
        "ptv3_zero_exact_baseline": {
            "hard_gate": args.zero_gate,
            "baseline_reference": baseline_reference_audit,
            "primitive_action_exact_count": exact_actions,
            "metric_vector_exact_count": exact_metrics,
            "decision_count": len(zero_decisions),
            "ground_zero_count": zero_ground,
            "decision_zero_count": zero_decision,
            "ground_argmax_equal_count": zero_ground_argmax,
            "decision_argmax_equal_count": zero_decision_argmax,
            "same_state_passed": same_state_passed,
            "independent_replay_passed": independent_replay_passed,
            "passed": zero_passed,
        },
        "coordinate_pre_ptv3_intervention": {
            "decision_count": len(coordinate_controls),
            "passed": coordinate_passed,
        },
        "wrong_scene_controls": wrong_audits,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
