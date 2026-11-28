#!/usr/bin/env python3
"""Fail-closed audit for the v30 MTU3D/R2R-VLNCE execution chain."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Iterable


SCHEMA = "nav3r-vlnce-r2r-mtu3d-ab/v30-ggf-candidate-local"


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--indices", default="")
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
            "raw_rgbd_ptv3",
            "wrong_scene_1",
            "wrong_scene_2",
            "wrong_scene_3",
        ),
    )
    parser.add_argument("--expected-zplusm-rejection-state-policy")
    args = parser.parse_args()

    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    selection = list(selection_payload["episodes"])
    indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(selection)))
    )
    require(len(indices) == len(set(indices)), "duplicate selection indices")
    require(all(0 <= index < len(selection) for index in indices), "index out of range")
    selected = {
        str(selection[index]["identity_sha256"]): selection[index] for index in indices
    }
    records = read_jsonl(args.record)
    indexed: dict[str, dict[str, Any]] = {}
    audited: list[dict[str, Any]] = []
    for record in records:
        identity = str(record.get("identity_sha256", ""))
        require(identity not in indexed, f"duplicate record identity: {identity}")
        indexed[identity] = record
        require(identity in selected, f"{identity}: not in frozen selection")
        expected = selected[identity]
        require(record.get("schema") == SCHEMA, f"{identity}: schema drift")
        require(record.get("task") == "vlnce", f"{identity}: task drift")
        require(record.get("status") == "complete", f"{identity}: incomplete")
        if args.expected_policy is not None:
            require(record.get("policy") == args.expected_policy, f"{identity}: policy drift")
        require(
            record.get("candidate_local_control_mode", "none")
            == args.expected_control_mode,
            f"{identity}: candidate-local control drift",
        )
        if args.expected_zplusm_rejection_state_policy is not None:
            require(
                record.get("zplusm_rejection_state_policy")
                == args.expected_zplusm_rejection_state_policy,
                f"{identity}: ZPlusM rejection-state policy drift",
            )
        require(str(record["scene_id"]) == str(expected["scene_id"]), f"{identity}: scene drift")
        require(str(record["episode_id"]) == str(expected["episode_id"]), f"{identity}: episode drift")
        require(record.get("official_goal_coordinates_passed_to_policy") is False, f"{identity}: endpoint leak to policy")
        require(record.get("official_goal_coordinates_passed_to_low_level_controller") is False, f"{identity}: endpoint leak to controller")
        require(record.get("low_level_controller") == "Habitat GreedyGeodesicFollower", f"{identity}: controller drift")
        require(record.get("oracle_shortest_path_controller_used") is True, f"{identity}: GGF disclosure missing")
        require(record.get("distance_to") == "POINT", f"{identity}: distance target drift")
        require(int(record["maximum_episode_steps"]) == 500, f"{identity}: step budget drift")
        require(record.get("sensor_resolution") == [224, 224], f"{identity}: RGB resolution drift")
        require(record.get("depth_sensor_resolution") == [256, 256], f"{identity}: depth resolution drift")
        require(math.isclose(float(record["sensor_hfov_degrees"]), 90.0, abs_tol=1.0e-9), f"{identity}: HFOV drift")
        require(math.isclose(float(record["sensor_height_m"]), 1.31, abs_tol=1.0e-9), f"{identity}: sensor height drift")
        require(math.isclose(float(record["agent_height_m"]), 1.41, abs_tol=1.0e-9), f"{identity}: agent height drift")
        require(math.isclose(float(record["agent_radius_m"]), 0.17, abs_tol=1.0e-9), f"{identity}: agent radius drift")
        require(record.get("allow_sliding") is True, f"{identity}: sliding drift")
        require(math.isclose(float(record["success_distance_m"]), 3.0, abs_tol=1.0e-9), f"{identity}: success radius drift")
        require(math.isclose(float(record["move_forward_step_m"]), 0.25, abs_tol=1.0e-9), f"{identity}: move step drift")
        require(math.isclose(float(record["navigation_turn_degrees"]), 15.0, abs_tol=1.0e-9), f"{identity}: turn angle drift")
        require(int(record["initial_scan_steps"]) == 24, f"{identity}: scan count drift")
        require(math.isclose(float(record["initial_scan_turn_degrees"]), 15.0, abs_tol=1.0e-9), f"{identity}: scan angle drift")
        require(math.isclose(float(record["initial_scan_full_rotation_degrees"]), 360.0, abs_tol=1.0e-9), f"{identity}: incomplete initial scan")
        require(record.get("initial_scan_uses_goal_category") is False, f"{identity}: scan instruction leak")
        require(record.get("initial_scan_uses_goal_coordinates") is False, f"{identity}: scan endpoint leak")
        require(record.get("initial_scan_consumes_step_budget") is True, f"{identity}: scan not counted")
        require(record.get("initial_scan_collects_multiview_rgbd") is True, f"{identity}: scan RGB-D missing")
        require(record.get("initial_scan_builds_cumulative_point_cloud") is True, f"{identity}: scan point cloud missing")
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
                control = (decision.get("details") or {}).get("wrong_scene_control") or {}
                require(control.get("schema") == "nav3r-online-wrong-scene-control/v30", f"{identity}: wrong-scene decision metadata missing")
                require(int(control.get("replica", -1)) == replica, f"{identity}: wrong-scene replica drift")
                require(control.get("source_split") == "train", f"{identity}: non-train wrong-scene source")
                require(control.get("same_scene") is False, f"{identity}: source is not a wrong scene")
                require(control.get("goal_coordinates_loaded") is False, f"{identity}: wrong-scene goal leak")
                require(control.get("selection_uses_navigation_outcomes") is False, f"{identity}: wrong-scene outcome leak")
                require(control.get("per_candidate_point_counts_exactly_matched") is True, f"{identity}: point count mismatch")
                require(control.get("per_candidate_semantic_counts_exactly_matched") is True, f"{identity}: semantic count mismatch")
        require(record.get("reference_path_role") == "sparse Matterport nav-graph route; not used for nDTW", f"{identity}: sparse path used incorrectly")
        require(int(record["ndtw_ground_truth_point_count"]) > 1, f"{identity}: dense nDTW GT missing")
        require(len(str(record["ndtw_ground_truth_sha256"])) == 64, f"{identity}: dense nDTW GT hash missing")

        trace = list(record["action_trace"])
        scan_steps = int(record["initial_scan_steps"])
        require(len(trace) == int(record["steps"]), f"{identity}: action count drift")
        require(len(trace) <= int(record["maximum_episode_steps"]), f"{identity}: step budget exceeded")
        require(len(trace) >= scan_steps, f"{identity}: truncated initial scan")
        for action in trace[:scan_steps]:
            require(action.get("phase") == "initial_scan", f"{identity}: scan phase drift")
            require(action.get("fixed_protocol_action") is True, f"{identity}: non-fixed scan action")
            require(action.get("goal_category_used") is False, f"{identity}: scan instruction leak")
            require(action.get("goal_coordinates_used") is False, f"{identity}: scan endpoint leak")
            require(float(action["horizontal_displacement_m"]) <= 1.0e-4 + 1.0e-8, f"{identity}: scan translation")
        for action in trace[scan_steps:]:
            require(action.get("planner_uses_navmesh") is True, f"{identity}: non-GGF navigation action")
            require(action.get("planner_follower_uses_official_goal_coordinates") is False, f"{identity}: follower endpoint leak")

        expected_success = float(
            bool(record["stop_called"]) and float(record["final_dtg_m"]) < 3.0
        )
        efficiency = float(record["initial_dtg_m"]) / max(
            float(record["initial_dtg_m"]), float(record["path_length_m"]), 1.0e-8
        )
        require(float(record["success"]) == expected_success, f"{identity}: SR drift")
        require(math.isclose(float(record["spl"]), expected_success * efficiency, rel_tol=0.0, abs_tol=1.0e-7), f"{identity}: SPL drift")
        for metric in ("soft_spl", "oracle_success", "ndtw", "sdtw"):
            value = float(record[metric])
            require(math.isfinite(value) and 0.0 <= value <= 1.0, f"{identity}: invalid {metric}")
        require(math.isclose(float(record["sdtw"]), expected_success * float(record["ndtw"]), rel_tol=0.0, abs_tol=1.0e-7), f"{identity}: SDTW drift")
        video = Path(record["video"])
        require(video.is_file() and video.stat().st_size > 1000, f"{identity}: video missing/truncated")
        audited.append(
            {
                "identity_sha256": identity,
                "scene_id": str(record["scene_id"]),
                "episode_id": str(record["episode_id"]),
                "success": float(record["success"]),
                "spl": float(record["spl"]),
                "ndtw": float(record["ndtw"]),
                "video_bytes": video.stat().st_size,
            }
        )

    require(set(indexed) == set(selected), f"selection/record mismatch: {len(indexed)}/{len(selected)}")
    report = {
        "schema": "nav3r-vlnce-v30-ggf-chain-audit/v1",
        "status": "passed",
        "episode_count": len(audited),
        "selection_indices": indices,
        "selection_sha256": selection_payload.get("selection_sha256"),
        "identity_set_exact": True,
        "official_endpoint_passed_to_policy": False,
        "official_endpoint_passed_to_low_level_controller": False,
        "ndtw_uses_official_dense_ground_truth": True,
        "low_level_controller": "Habitat GreedyGeodesicFollower",
        "expected_policy": args.expected_policy,
        "expected_control_mode": args.expected_control_mode,
        "expected_zplusm_rejection_state_policy": (
            args.expected_zplusm_rejection_state_policy
        ),
        "records": audited,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
