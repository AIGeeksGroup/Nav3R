#!/usr/bin/env python3
"""Fail-closed protocol audit for the strict HM3D ObjectNav v5 rerun."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any


POLICIES = ("mtu3d_baseline", "nav3r_zplusm_mtu3d")
PROMPTS = {
    "bed": "bed",
    "chair": "chair",
    "plant": "plant",
    "sofa": "sofa",
    "toilet": "toilet",
    "tv_monitor": "tv_monitor",
}
REDECISION_REASONS = {
    "initial_navigation_decision",
    "frontier_reached",
    "repeated_collision",
    "no_progress",
    "alternating_turns",
    "waypoint_action_budget",
    "object_waypoint_validation",
    "frontier_terminal_reached",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument("--indices", default="")
    parser.add_argument("--initial-scan-turns", type=int, default=24)
    parser.add_argument("--success-distance", type=float, default=0.10)
    parser.add_argument("--audit-json", type=Path, required=True)
    return parser.parse_args()


def close(actual: float, expected: float, *, tolerance: float = 1.0e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise RuntimeError(f"invalid JSONL {path}:{line_number}") from error
    return records


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        # The pinned Habitat environment ships imageio-ffmpeg's decoder but
        # not a separate ffprobe binary.  Decode the first frame and ask the
        # same backend to count frames, which is stricter than a size check.
        import imageio.v2 as imageio

        reader = imageio.get_reader(path)
        try:
            metadata = reader.get_meta_data()
            first = reader.get_data(0)
            frames = int(reader.count_frames())
        finally:
            reader.close()
        if frames < 1 or first.ndim != 3:
            raise RuntimeError(f"video has no decodable RGB frame: {path}")
        return {
            "path": str(path),
            "bytes": path.stat().st_size,
            "codec": metadata.get("codec"),
            "width": int(first.shape[1]),
            "height": int(first.shape[0]),
            "packets": frames,
            "duration": metadata.get("duration"),
            "probe_backend": "imageio-ffmpeg",
        }
    completed = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-select_streams", "v:0",
            "-count_packets",
            "-show_entries", "stream=codec_name,width,height,nb_read_packets,duration",
            "-of", "json",
            str(path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(completed.stdout).get("streams", [])
    if len(streams) != 1 or int(streams[0].get("nb_read_packets", 0)) < 1:
        raise RuntimeError(f"video has no readable video stream: {path}")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "codec": streams[0].get("codec_name"),
        "width": int(streams[0].get("width", 0)),
        "height": int(streams[0].get("height", 0)),
        "packets": int(streams[0].get("nb_read_packets", 0)),
        "duration": streams[0].get("duration"),
        "probe_backend": "ffprobe",
    }


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    require(
        selection.get("schema")
        in {
            "nav3r-hm3d-objectnav-selection/v5-strict",
            "nav3r-hm3d-objectnav-selection/v6-heldout-model",
        },
        "selection schema is not an audited strict/held-out version",
    )
    if selection.get("schema") == "nav3r-hm3d-objectnav-selection/v6-heldout-model":
        require(
            selection.get("development_scene_overlap_count") == 0,
            "v6 selection overlaps development scenes",
        )
        require(
            selection.get("model_scene_overlap_count") == 0,
            "v6 selection overlaps model train/validation scenes",
        )
        require(
            len(selection.get("excluded_development_scene_ids", [])) > 0,
            "v6 selection has no development-scene exclusion evidence",
        )
        require(
            len(selection.get("excluded_model_scene_ids", [])) > 0,
            "v6 selection has no model-scene exclusion evidence",
        )
        scene_counts = selection.get("scene_episode_counts", {})
        require(
            sum(int(value) for value in scene_counts.values())
            == int(selection.get("episode_count", -1)),
            "v6 scene episode counts do not cover the selection",
        )
        require(
            max(int(value) for value in scene_counts.values())
            <= int(selection.get("maximum_episodes_per_scene", 0)),
            "v6 selection exceeds the declared per-scene cap",
        )
    require(
        selection.get("evaluation_uses_all_official_goal_viewpoints") is True,
        "selection does not use every official goal viewpoint",
    )
    require(
        selection.get("filters_off_navmesh_goal_viewpoints_for_evaluation") is False,
        "selection still filters official goal viewpoints",
    )
    require(
        selection.get("uses_goal_coordinates_for_policy") is False,
        "selection permits goal coordinates in policy input",
    )
    episodes = selection["episodes"]
    indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(episodes)))
    )
    require(len(indices) == len(set(indices)), "audit indices contain duplicates")
    require(all(0 <= index < len(episodes) for index in indices), "audit index out of range")
    expected = {episodes[index]["identity_sha256"] for index in indices}
    require(len(expected) == len(indices), "selected identities are not unique")
    for index in indices:
        episode = episodes[index]
        require(int(episode["official_goal_viewpoint_count_audit"]) > 0, "empty official viewpoints")
        require(
            int(episode["navmesh_aligned_official_goal_viewpoint_count_audit"])
            <= int(episode["official_goal_viewpoint_count_audit"]),
            "invalid viewpoint audit counts",
        )

    record_paths = sorted(args.output_root.glob(f"records_{args.policy}_*.jsonl"))
    records = read_jsonl(record_paths)
    identities = [record.get("identity_sha256") for record in records]
    require(len(records) == len(expected), f"incomplete records: {len(records)}/{len(expected)}")
    require(set(identities) == expected, "record identities do not match frozen selection")
    require(len(identities) == len(set(identities)), "duplicate records")

    totals = {
        "steps": 0,
        "navigation_actions": 0,
        "decisions": 0,
        "stops": 0,
        "successes": 0,
        "navigation_geometry_updates": 0,
        "point_active_decisions": 0,
        "point_inactive_decisions": 0,
        "accepted_navigation_point_updates": 0,
        "rejected_navigation_point_updates": 0,
        "empty_stage1_memory_reuse_decisions": 0,
    }
    video_audits: list[dict[str, Any]] = []
    per_episode: list[dict[str, Any]] = []
    for record in records:
        identity = str(record["identity_sha256"])
        require(
            record.get("schema")
            == "nav3r-hm3d-objectnav-mtu3d-ab/v14-empty-rgbd-memory",
            f"{identity}: stale controller schema",
        )
        require(record.get("status") == "complete", f"{identity}: incomplete")
        require(record.get("policy") == args.policy, f"{identity}: policy mismatch")
        require(record.get("official_goal_coordinates_passed_to_policy") is False, f"{identity}: goal leak")
        require(record.get("oracle_shortest_path_controller_used") is False, f"{identity}: oracle controller")
        require(record.get("evaluation_uses_all_official_goal_viewpoints") is True, f"{identity}: not all viewpoints")
        require(record.get("evaluation_uses_only_navmesh_aligned_official_goal_viewpoints") is False, f"{identity}: filtered viewpoints")
        require(record.get("distance_to") == "VIEW_POINTS", f"{identity}: wrong DistanceToGoal mode")
        require(close(float(record["success_distance_m"]), args.success_distance), f"{identity}: success threshold")
        require(record.get("waypoint_commitment_enabled") is True, f"{identity}: no waypoint commitment")
        require(record.get("online_redecision_every_primitive_step") is False, f"{identity}: per-step decisions")
        require(record.get("online_redecision_every_post_scan_primitive_step") is False, f"{identity}: post-scan per-step decisions")
        require(record.get("decision_interval_steps") is None, f"{identity}: fixed decision interval")
        require(int(record.get("object_confirmations_required", 0)) == 2, f"{identity}: object confirmation protocol")
        require(close(float(record.get("navigation_turn_degrees", 0.0)), 30.0), f"{identity}: navigation turn quantum")
        require(float(record.get("turn_threshold_degrees", 0.0)) >= 15.0, f"{identity}: oscillatory turn threshold")
        require(int(record.get("planner_obstacle_inflation_cells", -1)) == 0, f"{identity}: unexpected occupancy inflation")
        require(close(float(record.get("move_forward_step_m", 0.0)), 0.25), f"{identity}: forward step")
        require(record.get("sensor_resolution") == [640, 480], f"{identity}: camera resolution")
        require(close(float(record.get("sensor_hfov_degrees", 0.0)), 42.0), f"{identity}: camera hfov")
        require(close(float(record.get("sensor_height_m", 0.0)), 1.31), f"{identity}: camera height")
        require(record.get("depth_range_m") == [0.5, 5.0], f"{identity}: depth range")
        require(close(float(record.get("agent_height_m", 0.0)), 1.41), f"{identity}: agent height")
        require(close(float(record.get("agent_radius_m", 0.0)), 0.17), f"{identity}: agent radius")
        require(record.get("allow_sliding") is False, f"{identity}: sliding enabled")
        require(
            record.get("mtu3d_goal_prompt_source")
            == "official_episode_object_category_verbatim",
            f"{identity}: MTU3D did not receive the official category verbatim",
        )
        require(
            record.get("mtu3d_intrinsic_aspect_convention")
            == "height_over_width",
            f"{identity}: wrong MTU3D intrinsic aspect convention",
        )
        require(
            record.get("occupancy_depth_unprojection")
            == "habitat_pinhole_z_depth_no_ray_normalization",
            f"{identity}: wrong occupancy depth unprojection",
        )
        require(
            record.get("failed_object_waypoint_recovery")
            == "model_ranked_sensor_frontier_after_stall",
            f"{identity}: missing sensor-only stalled-object recovery",
        )
        require(
            record.get("failed_object_recovery_uses_goal_coordinates") is False,
            f"{identity}: stalled-object recovery leaked goal coordinates",
        )
        require(
            record.get("failed_object_recovery_uses_navmesh") is False,
            f"{identity}: stalled-object recovery used navmesh",
        )
        require(
            record.get("frontier_memory_exhaustion_recovery")
            == "recycle_sensor_frontier_pool",
            f"{identity}: exhausted frontier pool can force object decisions",
        )
        require(
            record.get("frontier_terminal_escape")
            == "bounded_depth_scan_then_clear_forward",
            f"{identity}: missing bounded frontier-terminal escape",
        )
        require(
            record.get("empty_stage1_rgbd_handling")
            == "reuse_accumulated_object_memory_and_current_sensor_frontiers",
            f"{identity}: missing generic empty RGB-D window handling",
        )
        require(
            int(record.get("maximum_frontier_terminal_turns", 0)) == 6,
            f"{identity}: wrong frontier-terminal scan budget",
        )
        require(record.get("mtu3d_stage2_coordinate_frame") == "official_world", f"{identity}: non-official MTU3D coordinates")
        checkpoint_report = record.get("mtu3d_stage2_checkpoint_report") or {}
        require(checkpoint_report.get("strict_text_goal_coverage") is True, f"{identity}: incomplete OVON text-goal checkpoint")
        require(close(float(record.get("minimum_forward_displacement_m", 0.0)), 0.05), f"{identity}: collision threshold")
        require(record.get("collision_feedback_updates_occupancy") is True, f"{identity}: no collision feedback")
        require(
            record.get("collision_source")
            == "habitat_sim.step_observations.collided",
            f"{identity}: non-simulator collision source",
        )
        require(record.get("initial_scan_builds_cumulative_point_cloud") is True, f"{identity}: scan did not build cumulative 3D state")
        require(record.get("initial_scan_builds_native_mtu3d_3d_representation") is True, f"{identity}: native scan state missing")
        require(int(record.get("initial_scan_native_mtu3d_views", 0)) == args.initial_scan_turns, f"{identity}: native scan view count")
        require(
            record.get("initial_scan_builds_zplusm_point_cloud")
            is (args.policy == "nav3r_zplusm_mtu3d"),
            f"{identity}: zplusm scan provenance",
        )
        require(
            record.get("low_level_controller")
            == "online_rgbd_occupancy_astar_committed_subgoal_depth_clearance_collision_feedback",
            f"{identity}: controller mismatch",
        )

        actions = record["action_trace"]
        decisions = record["decision_trace"]
        require(int(record["steps"]) == len(actions), f"{identity}: action count mismatch")
        require(int(record["decision_count"]) == len(decisions), f"{identity}: decision count mismatch")
        require([int(action["step"]) for action in actions] == list(range(len(actions))), f"{identity}: non-contiguous steps")
        require(len(actions) >= args.initial_scan_turns, f"{identity}: short scan")
        scan = actions[: args.initial_scan_turns]
        navigation = actions[args.initial_scan_turns :]
        require(len(scan) == args.initial_scan_turns, f"{identity}: scan count")
        require(close(float(record["initial_scan_full_rotation_degrees"]), 360.0), f"{identity}: scan rotation")
        require(record.get("initial_scan_uses_goal_category") is False, f"{identity}: scan category leak")
        require(record.get("initial_scan_uses_goal_coordinates") is False, f"{identity}: scan coordinate leak")
        require(record.get("initial_scan_consumes_step_budget") is True, f"{identity}: scan not counted")
        for action in scan:
            require(action.get("phase") == "initial_scan", f"{identity}: scan phase")
            require(action.get("action") == "TURN_LEFT", f"{identity}: scan action")
            require(action.get("goal_category_used") is False, f"{identity}: scan category used")
            require(action.get("goal_coordinates_used") is False, f"{identity}: scan goal used")
        require(len(navigation) > 0, f"{identity}: no navigation actions")
        for navigation_index, action in enumerate(navigation):
            require(action.get("phase") == "navigation", f"{identity}: navigation phase")
            require(action.get("planner_uses_navmesh") is False, f"{identity}: navmesh planner used")
            require(
                action.get("planner_status")
                in {
                    "observed_free_astar",
                    "observed_free_astar_partial_missing_target_endpoint",
                    "observed_free_astar_partial_disconnected",
                    "rotate_in_place_no_observed_free_start",
                },
                f"{identity}: unsafe planner fallback",
            )
            point_update = action.get("navigation_point_update")
            if args.policy == "mtu3d_baseline":
                require(point_update is None, f"{identity}: baseline received point update")
            elif navigation_index == 0:
                require(
                    point_update is None,
                    f"{identity}: first navigation observation duplicated the final scan update",
                )
            else:
                require(point_update is not None, f"{identity}: missing navigation point update")
                runtime = point_update.get("zplusm_runtime") or {}
                if bool(runtime.get("zplusm_update_accepted", True)):
                    totals["accepted_navigation_point_updates"] += 1
                else:
                    totals["rejected_navigation_point_updates"] += 1
            if action.get("action") == "MOVE_FORWARD":
                require(
                    bool(action.get("collision"))
                    is bool(action.get("simulator_collision_observation")),
                    f"{identity}: collision does not match simulator flag",
                )
            if bool(action.get("frontier_terminal_escape_forward")):
                require(
                    action.get("frontier_terminal_reached") is True,
                    f"{identity}: escape forward without frontier terminal",
                )
                require(
                    action.get("action") == "MOVE_FORWARD",
                    f"{identity}: escape forward flag/action mismatch",
                )
                clearance = action.get("clearance_m") or {}
                require(
                    float(clearance.get("center", 0.0)) >= 0.45,
                    f"{identity}: frontier escape ignored live depth clearance",
                )

        for action_index, action in enumerate(navigation):
            if not bool(action.get("collision")):
                continue
            collision_update = action.get("collision_map_update") or {}
            require(collision_update.get("uses_navmesh") is False, f"{identity}: collision update used navmesh")
            require(bool(collision_update.get("collision_cell")), f"{identity}: collision was not mapped")
            if action_index + 1 < len(navigation):
                require(
                    navigation[action_index + 1].get("collision_recovery_turn") is True,
                    f"{identity}: collision was not followed by recovery turn",
                )

        decision_steps = [int(decision["step"]) for decision in decisions]
        require(decision_steps == sorted(set(decision_steps)), f"{identity}: duplicate/out-of-order decisions")
        require(decision_steps and decision_steps[0] == args.initial_scan_turns, f"{identity}: first decision is not post-scan")
        require(len(decisions) < len(navigation), f"{identity}: model still decides every primitive step")
        for decision_index, decision in enumerate(decisions):
            require(decision.get("decision_reason") in REDECISION_REASONS, f"{identity}: invalid redecision reason")
            require(decision.get("official_goal_category") == record["object_category"], f"{identity}: category mismatch")
            require(decision.get("goal_prompt") == PROMPTS[record["object_category"]], f"{identity}: prompt mismatch")
            details = decision.get("details") or {}
            input_view_count = int(details.get("input_view_count", -1))
            valid_stage1_view_count = int(
                details.get("valid_stage1_view_count", -1)
            )
            require(
                0 <= valid_stage1_view_count <= input_view_count,
                f"{identity}: invalid stage-1 RGB-D view count",
            )
            empty_stage1_memory_reuse = bool(
                details.get("empty_stage1_memory_reuse")
            )
            require(
                empty_stage1_memory_reuse
                is (valid_stage1_view_count == 0),
                f"{identity}: empty stage-1 provenance mismatch",
            )
            totals["empty_stage1_memory_reuse_decisions"] += int(
                empty_stage1_memory_reuse
            )
            raw_frontier_count = int(decision.get("raw_frontier_count", 0))
            unvisited_frontier_count = int(
                decision.get("unvisited_frontier_count", 0)
            )
            require(
                raw_frontier_count == 0 or unvisited_frontier_count > 0,
                f"{identity}: non-empty sensor frontier pool was exhausted",
            )
            fallback = decision.get("model_ranked_frontier_fallback")
            if fallback is not None:
                require(
                    decision.get("raw_model_is_object_target") is True,
                    f"{identity}: frontier fallback did not replace an object",
                )
                require(
                    decision.get("is_object_target") is False,
                    f"{identity}: frontier fallback still marked as object",
                )
                require(
                    fallback.get("uses_goal_coordinates") is False,
                    f"{identity}: frontier fallback leaked goal coordinates",
                )
                require(
                    fallback.get("uses_navmesh") is False,
                    f"{identity}: frontier fallback used navmesh",
                )
            if decision_index == 0:
                require(
                    int(decision.get("observation_window_views", 0))
                    == args.initial_scan_turns,
                    f"{identity}: first decision did not receive full scan",
                )
                require(
                    int(decision.get("initial_scan_views_used", 0))
                    == args.initial_scan_turns,
                    f"{identity}: initial scan view audit mismatch",
                )
                require(
                    int(details.get("input_view_count", 0))
                    == args.initial_scan_turns,
                    f"{identity}: MTU3D did not process full scan",
                )
                require(
                    int(details.get("cumulative_object_count_after_merge", 0)) > 0,
                    f"{identity}: scan produced no native MTU3D objects",
                )
            point_active = bool(details.get("nav3r_point_branch_active"))
            totals["point_active_decisions" if point_active else "point_inactive_decisions"] += 1
            if args.policy == "nav3r_zplusm_mtu3d":
                require(point_active, f"{identity}: Nav3R decision without active point branch")
                require(float(details.get("nav3r_decision_max_abs_delta", math.inf)) <= 1.0e-6, f"{identity}: point branch changed decision head")
            else:
                require(not point_active, f"{identity}: baseline point branch active")

        initial = float(record["initial_dtg_m"])
        final = float(record["final_dtg_m"])
        path_length = float(record["path_length_m"])
        stop = bool(record["stop_called"])
        require(all(math.isfinite(value) and value >= 0 for value in (initial, final, path_length)), f"{identity}: invalid metric input")
        expected_success = float(stop and final < args.success_distance)
        expected_spl = expected_success * initial / max(initial, path_length)
        soft_success = max(0.0, 1.0 - final / max(initial, 1.0e-8))
        expected_soft_spl = soft_success * initial / max(initial, path_length)
        require(close(float(record["success"]), expected_success), f"{identity}: SR formula mismatch")
        require(close(float(record["spl"]), expected_spl), f"{identity}: SPL formula mismatch")
        require(close(float(record["soft_spl"]), expected_soft_spl), f"{identity}: SoftSPL formula mismatch")
        stop_actions = [action for action in navigation if action.get("action") == "STOP"]
        require(len(stop_actions) == int(stop), f"{identity}: STOP trace mismatch")
        if stop_actions:
            require(bool(stop_actions[0].get("object_reached_reason")), f"{identity}: STOP lacks policy reason")
            require(
                int(stop_actions[0].get("object_confirmation_count", 0)) >= 2,
                f"{identity}: STOP lacks repeated object confirmation",
            )

        video_path = Path(record["video"])
        require(video_path.is_file(), f"{identity}: missing video")
        video = probe_video(video_path)
        require(video["packets"] == len(actions), f"{identity}: video/action frame mismatch")
        video_audits.append(video)
        totals["steps"] += len(actions)
        totals["navigation_actions"] += len(navigation)
        totals["decisions"] += len(decisions)
        totals["stops"] += int(stop)
        totals["successes"] += int(expected_success)
        totals["navigation_geometry_updates"] += int(record["navigation_geometry_update_requests"])
        per_episode.append(
            {
                "identity_sha256": identity,
                "object_category": record["object_category"],
                "steps": len(actions),
                "navigation_actions": len(navigation),
                "decisions": len(decisions),
                "decision_per_navigation_action": len(decisions) / len(navigation),
                "stop_called": stop,
                "success": expected_success,
                "initial_dtg_m": initial,
                "final_dtg_m": final,
                "path_length_m": path_length,
                "video_packets": video["packets"],
            }
        )

    if args.policy == "nav3r_zplusm_mtu3d":
        require(totals["point_active_decisions"] == totals["decisions"], "not all Nav3R decisions used points")
        require(totals["accepted_navigation_point_updates"] > 0, "no accepted navigation point updates")
        require(
            totals["navigation_geometry_updates"]
            >= max(totals["navigation_actions"] - len(records) - totals["stops"], 0),
            "post-scan non-duplicate Nav3R observations did not update geometry",
        )
    else:
        require(totals["point_active_decisions"] == 0, "baseline used point branch")
        require(totals["navigation_geometry_updates"] == 0, "baseline updated point geometry")

    payload = {
        "schema": "nav3r-hm3d-objectnav-audit/v14-empty-rgbd-memory",
        "status": "pass",
        "policy": args.policy,
        "selection_sha256": selection["selection_sha256"],
        "record_files": [str(path) for path in record_paths],
        "record_count": len(records),
        "totals": totals,
        "decision_per_navigation_action": totals["decisions"] / totals["navigation_actions"],
        "episodes": per_episode,
        "videos": video_audits,
    }
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    args.audit_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
