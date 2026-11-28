#!/usr/bin/env python3
"""Fail-closed audit for the v26 MTU3D/ObjectNav GGF execution chain."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable

import numpy as np


SCHEMA = "nav3r-hm3d-objectnav-mtu3d-ab/v26-ggf-candidate-local"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        require(path.is_file(), f"missing record file: {path}")
        with path.open("r", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def updates(record: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for action in record["action_trace"]:
        response = (
            action.get("scan_update")
            if action.get("phase") == "initial_scan"
            else action.get("navigation_point_update")
        )
        runtime = (response or {}).get("zplusm_runtime") or {}
        if "zplusm_update_accepted" in runtime:
            result.append(runtime)
    return result


def expected_habitat_metric(
    record: dict[str, Any], threshold: float
) -> tuple[float, float]:
    """Habitat ObjectNav Success/SPL: STOP and geodesic DTG < threshold."""

    success = float(
        bool(record["stop_called"])
        and float(record["final_dtg_m"]) < threshold
    )
    efficiency = float(record["initial_dtg_m"]) / max(
        float(record["initial_dtg_m"]), float(record["path_length_m"]), 1.0e-8
    )
    return success, success * efficiency


def expected_mtu3d_metric(
    record: dict[str, Any], threshold: float
) -> tuple[float, float]:
    """MTU3D hm3d-online metric: geodesic DTG <= threshold, without STOP."""

    success = float(float(record["final_dtg_m"]) <= threshold)
    efficiency = float(record["initial_dtg_m"]) / max(
        float(record["initial_dtg_m"]), float(record["path_length_m"]), 1.0e-8
    )
    return success, success * efficiency


def parse_indices(specification: str, selection_size: int) -> list[int]:
    if not specification:
        return list(range(selection_size))
    indices: list[int] = []
    for raw in specification.split(","):
        token = raw.strip()
        if not token:
            continue
        if "-" in token:
            first, last = (int(value) for value in token.split("-", 1))
            if last < first:
                raise ValueError(f"descending audit range: {token}")
            indices.extend(range(first, last + 1))
        else:
            indices.append(int(token))
    require(
        bool(indices)
        and len(indices) == len(set(indices))
        and all(0 <= index < selection_size for index in indices),
        "audit indices must be unique and within the frozen selection",
    )
    return indices


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--indices",
        default="",
        help="optional comma-separated frozen-selection indices for staged audit",
    )
    parser.add_argument("--minimum-zplusm-acceptance", type=float, default=0.90)
    parser.add_argument("--require-zplusm", action="store_true")
    parser.add_argument(
        "--allow-cpl-no-point-baseline-abstention",
        action="store_true",
        help=(
            "accept only explicitly audited decisions that used the exact frozen "
            "MTU3D baseline because no quality-gated point cache existed"
        ),
    )
    parser.add_argument(
        "--expected-adapter-kind",
        default=None,
        help="optional exact point-adapter runtime kind, for example candidate_local_v44",
    )
    parser.add_argument(
        "--expected-adapter-sha256",
        default=None,
        help="optional exact SHA-256 of the point-adapter checkpoint",
    )
    parser.add_argument(
        "--expected-zplusm-rejection-state-policy",
        default=None,
        help="optional exact cumulative-reconstruction rejection state policy",
    )
    parser.add_argument(
        "--expected-policy",
        choices=("mtu3d_baseline", "nav3r_zplusm_mtu3d"),
    )
    parser.add_argument(
        "--expected-control-mode",
        default="none",
        choices=(
            "none",
            "zero_point_evidence",
            "candidate_binding_shuffle",
            "ptv3_backbone_zero",
            "semantic_zero",
            "coordinate_shuffle",
            "semantic_shuffle",
            "pre_ptv3_coordinate_binding_shuffle",
            "pre_ptv3_axis_scramble",
            "raw_rgbd_ptv3",
            "wrong_scene_1",
            "wrong_scene_2",
            "wrong_scene_3",
        ),
    )
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selection_rows = list(selection["episodes"])
    requested_indices = parse_indices(args.indices, len(selection_rows))
    selected = {
        str(selection_rows[index]["identity_sha256"]): selection_rows[index]
        for index in requested_indices
    }
    records = read_jsonl(args.record)
    indexed: dict[str, dict[str, Any]] = {}
    audited = []
    point_active_decisions = 0
    no_point_baseline_abstentions = 0
    accepted_errors_median = []
    accepted_errors_p90 = []
    for record in records:
        identity = str(record["identity_sha256"])
        require(identity not in indexed, f"duplicate record identity: {identity}")
        indexed[identity] = record
        require(record.get("schema") == SCHEMA, f"{identity}: schema drift")
        require(record.get("task") == "objectnav", f"{identity}: task drift")
        require(record.get("status") == "complete", f"{identity}: incomplete")
        if args.expected_policy is not None:
            require(
                record.get("policy") == args.expected_policy,
                f"{identity}: policy drift",
            )
        require(
            record.get("candidate_local_control_mode", "none")
            == args.expected_control_mode,
            f"{identity}: candidate-local control drift",
        )
        if args.expected_adapter_kind is not None:
            require(
                record.get("point_adapter_kind") == args.expected_adapter_kind,
                f"{identity}: point-adapter kind drift",
            )
            if args.expected_adapter_kind == "candidate_local_v152":
                acceptance = record.get("v152_runtime_acceptance") or {}
                require(
                    acceptance.get("heldout_causal_gate_passed") is True,
                    f"{identity}: v152 held-out causal acceptance missing",
                )
                require(
                    acceptance.get("formal_hm3d_validation_touched") is False,
                    f"{identity}: v152 deployment touched formal HM3D validation",
                )
                adapter_report = record.get("point_adapter_training_report") or {}
                require(
                    len(str(adapter_report.get("sha256", ""))) == 64,
                    f"{identity}: v152 immutable training-report hash missing",
                )
            if args.expected_adapter_kind == "candidate_local_v166":
                acceptance = record.get("v166_runtime_acceptance") or {}
                require(
                    acceptance.get("heldout_fold_checks_passed") is True,
                    f"{identity}: v166 external-fold acceptance missing",
                )
                require(
                    acceptance.get("formal_hm3d_validation_touched") is False,
                    f"{identity}: v166 pilot touched formal HM3D validation",
                )
                require(
                    acceptance.get("formal_efficacy_claim_eligible") is False,
                    f"{identity}: exploratory v166 pilot was mislabeled formal",
                )
                require(
                    acceptance.get("exploratory_closed_loop_only") is True,
                    f"{identity}: v166 exploratory restriction missing",
                )
                adapter_report = record.get("point_adapter_training_report") or {}
                require(
                    len(str(adapter_report.get("sha256", ""))) == 64,
                    f"{identity}: v166 immutable training-report hash missing",
                )
                decision_trace = list(record.get("decision_trace") or [])
                require(decision_trace, f"{identity}: v166 decision trace missing")
                for decision in decision_trace:
                    audit = (decision.get("details") or {}).get(
                        "v166_joint_action_audit"
                    ) or {}
                    require(
                        audit.get("gate_mode") == "public",
                        f"{identity}: v166 public joint-action audit missing",
                    )
                    require(
                        int(audit.get("valid_candidate_count", 0)) > 0,
                        f"{identity}: v166 has no valid candidates",
                    )
        if args.expected_adapter_sha256 is not None:
            require(
                record.get("point_adapter_checkpoint_sha256")
                == args.expected_adapter_sha256,
                f"{identity}: point-adapter checkpoint drift",
            )
        if args.expected_zplusm_rejection_state_policy is not None:
            require(
                record.get("zplusm_rejection_state_policy")
                == args.expected_zplusm_rejection_state_policy,
                f"{identity}: ZPlusM rejection state policy drift",
            )
        require(identity in selected, f"{identity}: not in frozen selection")
        expected = selected[identity]
        require(str(record["scene_id"]) == str(expected["scene_id"]), f"{identity}: scene drift")
        require(str(record["episode_id"]) == str(expected["episode_id"]), f"{identity}: episode drift")
        require(record.get("official_goal_coordinates_passed_to_policy") is False, f"{identity}: policy goal leak")
        require(record.get("official_goal_coordinates_passed_to_low_level_controller") is False, f"{identity}: follower goal leak")
        require(record.get("low_level_controller") == "Habitat GreedyGeodesicFollower", f"{identity}: controller drift")
        require(record.get("low_level_controller_is_oracle_navmesh_executor") is True, f"{identity}: navmesh disclosure missing")
        require(record.get("oracle_shortest_path_controller_used") is True, f"{identity}: follower disclosure missing")
        require(float(record["official_start_navmesh_horizontal_snap_distance_m"]) <= 1.0e-4 + 1.0e-8, f"{identity}: start/navmesh misalignment")
        require(record.get("distance_to") == "VIEW_POINTS", f"{identity}: distance target drift")
        require(record.get("evaluation_uses_all_official_goal_viewpoints") is True, f"{identity}: goal viewpoint filtering")
        require(record.get("evaluation_uses_only_navmesh_aligned_official_goal_viewpoints") is False, f"{identity}: filtered goal viewpoint evaluation")
        require(int(record["official_goal_viewpoint_count"]) > 0, f"{identity}: empty goal viewpoints")
        require(int(record["maximum_episode_steps"]) == 500, f"{identity}: step budget drift")
        require(record.get("sensor_resolution") == [640, 360], f"{identity}: RGB resolution drift")
        require(record.get("depth_sensor_resolution") == [640, 360], f"{identity}: depth resolution drift")
        require(math.isclose(float(record["sensor_hfov_degrees"]), 42.0, abs_tol=1.0e-9), f"{identity}: HFOV drift")
        require(math.isclose(float(record["sensor_height_m"]), 1.31, abs_tol=1.0e-9), f"{identity}: sensor height drift")
        require(math.isclose(float(record["agent_height_m"]), 1.41, abs_tol=1.0e-9), f"{identity}: agent height drift")
        require(math.isclose(float(record["agent_radius_m"]), 0.17, abs_tol=1.0e-9), f"{identity}: agent radius drift")
        require(record.get("allow_sliding") is False, f"{identity}: sliding drift")
        require(math.isclose(float(record["move_forward_step_m"]), 0.25, abs_tol=1.0e-9), f"{identity}: move step drift")
        require(math.isclose(float(record["navigation_turn_degrees"]), 30.0, abs_tol=1.0e-9), f"{identity}: turn angle drift")
        require(int(record["initial_scan_steps"]) == 12, f"{identity}: scan count drift")
        require(math.isclose(float(record["initial_scan_turn_degrees"]), 30.0, abs_tol=1.0e-9), f"{identity}: scan angle drift")
        require(math.isclose(float(record["initial_scan_full_rotation_degrees"]), 360.0, abs_tol=1.0e-9), f"{identity}: incomplete initial scan")
        require(record.get("initial_scan_uses_goal_category") is False, f"{identity}: scan category leak")
        require(record.get("initial_scan_uses_goal_coordinates") is False, f"{identity}: scan coordinate leak")
        require(record.get("initial_scan_consumes_step_budget") is True, f"{identity}: scan not counted")
        require(record.get("initial_scan_collects_multiview_rgbd") is True, f"{identity}: scan RGB-D missing")
        require(record.get("initial_scan_builds_cumulative_point_cloud") is True, f"{identity}: scan point cloud missing")
        if record.get("policy") == "nav3r_zplusm_mtu3d":
            require(
                isinstance(record.get("point_adapter_checkpoint_sha256"), str)
                and len(record["point_adapter_checkpoint_sha256"]) == 64,
                f"{identity}: point-adapter checkpoint identity missing",
            )
            require(
                isinstance(record.get("point_encoder_checkpoint_sha256"), str)
                and len(record["point_encoder_checkpoint_sha256"]) == 64,
                f"{identity}: PTv3 checkpoint identity missing",
            )
            require(
                isinstance(record.get("zplusm_checkpoint_sha256"), str)
                and len(record["zplusm_checkpoint_sha256"]) == 64,
                f"{identity}: ZPlusM checkpoint identity missing",
            )
        if args.expected_control_mode == "raw_rgbd_ptv3":
            require(record.get("point_source_mode") == "raw_habitat_rgbd_accumulation", f"{identity}: raw RGB-D point source drift")
            require(record.get("zplusm_runtime_used") is False, f"{identity}: raw control unexpectedly ran ZPlusM")
            require(record.get("initial_scan_builds_zplusm_point_cloud") is False, f"{identity}: raw control mislabeled as ZPlusM")
            require(record.get("initial_scan_builds_raw_rgbd_point_cloud") is True, f"{identity}: raw point cloud missing")
        elif record.get("policy") == "nav3r_zplusm_mtu3d":
            require(record.get("point_source_mode") == "zplusm_reconstruction", f"{identity}: ZPlusM point source drift")
            require(record.get("zplusm_runtime_used") is True, f"{identity}: ZPlusM runtime was bypassed")
            require(record.get("initial_scan_builds_zplusm_point_cloud") is True, f"{identity}: ZPlusM scan map missing")
        if args.expected_control_mode.startswith("wrong_scene_"):
            bank = record.get("wrong_scene_bank") or {}
            require(bank.get("source_split") == "train", f"{identity}: wrong-scene bank is not train-only")
            require(bank.get("selection_uses_navigation_outcomes") is False, f"{identity}: wrong-scene bank used outcomes")
            require(bank.get("goal_coordinates_in_source_caches") is False, f"{identity}: wrong-scene cache goal leak")
            require(int(bank.get("scene_count", 0)) >= 3, f"{identity}: insufficient wrong-scene bank diversity")
            require(record.get("point_fusion_evidence_mode") == "matched_train_wrong_scene_candidate_local_memory", f"{identity}: wrong-scene fusion provenance drift")
            replica = int(args.expected_control_mode.rsplit("_", 1)[-1])
            require(record.get("decision_trace"), f"{identity}: missing wrong-scene decisions")
            for decision in record["decision_trace"]:
                details = decision.get("details") or {}
                if details.get("nav3r_no_point_baseline_abstention") is True:
                    continue
                control = details.get("wrong_scene_control") or {}
                require(control.get("schema") == "nav3r-online-wrong-scene-control/v30", f"{identity}: wrong-scene decision metadata missing")
                require(int(control.get("replica", -1)) == replica, f"{identity}: wrong-scene replica drift")
                require(control.get("source_split") == "train", f"{identity}: non-train wrong-scene source")
                require(control.get("same_scene") is False, f"{identity}: source is not a wrong scene")
                require(control.get("goal_coordinates_loaded") is False, f"{identity}: wrong-scene goal leak")
                require(control.get("selection_uses_navigation_outcomes") is False, f"{identity}: wrong-scene outcome leak")
                require(control.get("per_candidate_point_counts_exactly_matched") is True, f"{identity}: point count mismatch")
                require(control.get("per_candidate_semantic_counts_exactly_matched") is True, f"{identity}: semantic count mismatch")

        scan_steps = int(record["initial_scan_steps"])
        trace = list(record["action_trace"])
        require(len(trace) == int(record["steps"]), f"{identity}: action count drift")
        require(len(trace) <= int(record["maximum_episode_steps"]), f"{identity}: step budget exceeded")
        require(len(trace) >= scan_steps, f"{identity}: truncated initial scan")
        for action in trace[:scan_steps]:
            require(action.get("phase") == "initial_scan", f"{identity}: scan phase drift")
            require(action.get("fixed_protocol_action") is True, f"{identity}: non-fixed scan action")
            require(action.get("goal_category_used") is False, f"{identity}: scan category leak")
            require(action.get("goal_coordinates_used") is False, f"{identity}: scan goal leak")
            require(float(action["horizontal_displacement_m"]) <= 1.0e-4 + 1.0e-8, f"{identity}: scan translation")
        for action in trace[scan_steps:]:
            require(action.get("planner_uses_navmesh") is True, f"{identity}: non-GGF navigation action")
            require(action.get("planner_follower_uses_official_goal_coordinates") is False, f"{identity}: action follower goal leak")

        if record.get("policy") == "nav3r_zplusm_mtu3d":
            decision_trace = list(record.get("decision_trace") or [])
            require(decision_trace, f"{identity}: missing Nav3R decisions")
            for decision in decision_trace:
                details = decision.get("details") or {}
                if details.get("nav3r_point_branch_active") is True:
                    point_active_decisions += 1
                    continue
                no_point_baseline_abstentions += 1
                require(
                    args.allow_cpl_no_point_baseline_abstention,
                    f"{identity}: inactive point branch without cpl abstention contract",
                )
                require(
                    details.get("nav3r_no_point_baseline_abstention") is True
                    and details.get("nav3r_no_point_exact_baseline_code_path") is True,
                    f"{identity}: no-point decision did not use exact baseline path",
                )
                require(
                    details.get("nav3r_no_point_goal_coordinates_used") is False
                    and details.get("nav3r_no_point_teacher_labels_used") is False
                    and details.get("nav3r_no_point_navigation_outcomes_used") is False,
                    f"{identity}: no-point baseline abstention is not target-independent",
                )
                require(
                    isinstance(
                        details.get("nav3r_no_point_baseline_abstention_reason"), str
                    )
                    and bool(details["nav3r_no_point_baseline_abstention_reason"]),
                    f"{identity}: no-point baseline abstention reason missing",
                )

        habitat_success, habitat_spl = expected_habitat_metric(record, 0.10)
        mtu3d_success, mtu3d_spl = expected_mtu3d_metric(record, 0.25)
        for suffix, success, spl in (
            ("010m", habitat_success, habitat_spl),
            ("025m", mtu3d_success, mtu3d_spl),
        ):
            require(float(record[f"success_{suffix}"]) == success, f"{identity}: SR {suffix} drift")
            require(math.isclose(float(record[f"spl_{suffix}"]), spl, rel_tol=0.0, abs_tol=1.0e-7), f"{identity}: SPL {suffix} drift")
        require(float(record["success"]) == habitat_success, f"{identity}: primary SR drift")
        require(math.isclose(float(record["spl"]), habitat_spl, rel_tol=0.0, abs_tol=1.0e-7), f"{identity}: primary SPL drift")
        require(record.get("success_010m_requires_stop") is True, f"{identity}: Habitat STOP semantics drift")
        require(record.get("success_025m_requires_stop") is False, f"{identity}: MTU3D STOP semantics drift")
        require("Habitat ObjectNav Success" in str(record.get("success_010m_source")), f"{identity}: Habitat metric source missing")
        require("MTU3D hm3d-online/ovon-nav.py" in str(record.get("success_025m_source")), f"{identity}: MTU3D metric source missing")

        video = Path(record["video"])
        require(video.is_file() and video.stat().st_size > 1000, f"{identity}: video missing/truncated")
        runtime_rows = updates(record)
        valid = [row for row in runtime_rows if row["zplusm_update_accepted"] is not None]
        accepted = [row for row in valid if row["zplusm_update_accepted"]]
        if args.require_zplusm:
            require(valid, f"{identity}: no ZPlusM update audit")
            rate = len(accepted) / len(valid)
        else:
            rate = None if not valid else len(accepted) / len(valid)
        accepted_errors_median.extend(float(row["metric_depth_error_median_m"]) for row in accepted)
        accepted_errors_p90.extend(float(row["metric_depth_error_p90_m"]) for row in accepted)
        audited.append(
            {
                "identity_sha256": identity,
                "scene_id": str(record["scene_id"]),
                "episode_id": str(record["episode_id"]),
                "zplusm_accepted": len(accepted),
                "zplusm_valid_attempts": len(valid),
                "zplusm_acceptance_rate": rate,
                "success_010m": float(record["success_010m"]),
                "success_025m": float(record["success_025m"]),
                "video_bytes": video.stat().st_size,
            }
        )

    require(set(indexed) == set(selected), f"selection/record mismatch: {len(indexed)}/{len(selected)}")
    combined_zplusm_accepted = sum(row["zplusm_accepted"] for row in audited)
    combined_zplusm_attempts = sum(row["zplusm_valid_attempts"] for row in audited)
    combined_zplusm_acceptance = (
        combined_zplusm_accepted / combined_zplusm_attempts
        if combined_zplusm_attempts
        else None
    )
    if args.require_zplusm:
        require(args.expected_control_mode != "raw_rgbd_ptv3", "raw RGB-D control cannot satisfy --require-zplusm")
        require(combined_zplusm_attempts > 0, "no ZPlusM attempts in audited records")
        require(
            combined_zplusm_acceptance is not None
            and combined_zplusm_acceptance >= args.minimum_zplusm_acceptance,
            "combined ZPlusM acceptance below threshold: "
            f"{combined_zplusm_acceptance:.6f} < {args.minimum_zplusm_acceptance:.6f}",
        )
    if args.expected_policy == "nav3r_zplusm_mtu3d":
        require(point_active_decisions > 0, "point branch never became active")
    report = {
        "schema": "nav3r-objectnav-v26-ggf-chain-audit/v2",
        "status": "passed",
        "episode_count": len(audited),
        "selection_indices": requested_indices,
        "selection_sha256": selection["selection_sha256"],
        "identity_set_exact": True,
        "official_goal_coordinates_passed_to_policy": False,
        "official_goal_coordinates_passed_to_low_level_controller": False,
        "low_level_controller": "Habitat GreedyGeodesicFollower",
        "expected_policy": args.expected_policy,
        "expected_control_mode": args.expected_control_mode,
        "expected_adapter_kind": args.expected_adapter_kind,
        "expected_adapter_sha256": args.expected_adapter_sha256,
        "expected_zplusm_rejection_state_policy": (
            args.expected_zplusm_rejection_state_policy
        ),
        "habitat_010m_requires_stop": True,
        "mtu3d_025m_requires_stop": False,
        "minimum_zplusm_acceptance": float(args.minimum_zplusm_acceptance),
        "zplusm_accepted": combined_zplusm_accepted,
        "zplusm_valid_attempts": combined_zplusm_attempts,
        "zplusm_acceptance_combined": combined_zplusm_acceptance,
        "point_active_decision_count": point_active_decisions,
        "no_point_baseline_abstention_count": no_point_baseline_abstentions,
        "zplusm_acceptance_min": (
            min(row["zplusm_acceptance_rate"] for row in audited)
            if args.require_zplusm
            else None
        ),
        "accepted_metric_depth_error_median_median_m": (
            float(np.median(accepted_errors_median)) if accepted_errors_median else None
        ),
        "accepted_metric_depth_error_p90_median_m": (
            float(np.median(accepted_errors_p90)) if accepted_errors_p90 else None
        ),
        "records": audited,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
