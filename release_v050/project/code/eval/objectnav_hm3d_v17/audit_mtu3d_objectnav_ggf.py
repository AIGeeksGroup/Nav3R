#!/usr/bin/env python3
"""Fail-closed audit for the MTU3D -> Habitat GGF ObjectNav protocol."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
from typing import Any


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def close(actual: float, expected: float, tolerance: float = 1.0e-6) -> bool:
    return math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    return records


def probe_video(path: Path) -> dict[str, Any]:
    require(path.is_file() and path.stat().st_size > 0, f"missing video: {path}")
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        completed = subprocess.run(
            [
                ffprobe,
                "-v", "error",
                "-select_streams", "v:0",
                "-count_packets",
                "-show_entries", "stream=codec_name,width,height,nb_read_packets",
                "-of", "json",
                str(path),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        stream = json.loads(completed.stdout)["streams"][0]
        frames = int(stream["nb_read_packets"])
        result = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "frames": frames,
            "codec": stream.get("codec_name"),
            "width": int(stream.get("width", 0)),
            "height": int(stream.get("height", 0)),
        }
    else:
        import imageio.v2 as imageio

        reader = imageio.get_reader(path)
        try:
            first = reader.get_data(0)
            frames = int(reader.count_frames())
        finally:
            reader.close()
        result = {
            "path": str(path),
            "bytes": path.stat().st_size,
            "frames": frames,
            "codec": None,
            "width": int(first.shape[1]),
            "height": int(first.shape[0]),
        }
    require(result["frames"] > 0, f"video has no frames: {path}")
    require(result["width"] == 480 and result["height"] == 640, f"video size: {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--indices", default="")
    parser.add_argument("--audit-json", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    require(
        selection.get("schema")
        in {
            "nav3r-hm3d-objectnav-selection/v5-strict",
            "nav3r-hm3d-objectnav-selection/v6-heldout-model",
        },
        "selection is not an audited v5/v6 schema",
    )
    require(selection.get("uses_goal_coordinates_for_policy") is False, "selection goal leak")
    require(selection.get("evaluation_uses_all_official_goal_viewpoints") is True, "viewpoint filtering")
    if "navmesh_snap_filter_mode" in selection:
        require(
            selection.get("navmesh_snap_filter_mode")
            == "disabled_official_episode_validity",
            "formal v18 selection used a non-official snap filter",
        )
        require(
            selection.get("requires_start_on_navmesh") is False,
            "formal v18 selection altered official starts",
        )
    if selection.get("schema") == "nav3r-hm3d-objectnav-selection/v6-heldout-model":
        require(selection.get("development_scene_overlap_count") == 0, "development overlap")
        require(selection.get("model_scene_overlap_count") == 0, "model overlap")
    episodes = selection["episodes"]
    indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(episodes)))
    )
    expected = {episodes[index]["identity_sha256"] for index in indices}
    records = read_jsonl(sorted(args.output_root.glob(f"records_{args.policy}_*.jsonl")))
    require(len(records) == len(expected), f"incomplete records {len(records)}/{len(expected)}")
    require({record["identity_sha256"] for record in records} == expected, "identity mismatch")

    totals = {
        "episodes": len(records),
        "steps": 0,
        "decisions": 0,
        "stops": 0,
        "successes": 0,
        "collisions": 0,
        "follower_failures": 0,
        "accepted_point_updates": 0,
        "rejected_point_updates": 0,
        "nonzero_ground_residual_decisions": 0,
        "nonzero_stop_explore_residual_decisions": 0,
    }
    videos: list[dict[str, Any]] = []
    endpoint_errors: list[float] = []
    for record in records:
        identity = str(record["identity_sha256"])
        require(record.get("schema") == "nav3r-hm3d-objectnav-mtu3d-ggf/v16", f"{identity}: schema")
        require(record.get("status") == "complete", f"{identity}: incomplete")
        require(record.get("policy") == args.policy, f"{identity}: policy")
        require(record.get("policy_receives_goal_coordinates") is False, f"{identity}: policy goal leak")
        require(record.get("follower_receives_goal_coordinates") is False, f"{identity}: follower goal leak")
        require(record.get("stop_uses_goal_coordinates") is False, f"{identity}: stop goal leak")
        require(record.get("evaluation_only_uses_official_goal_viewpoints") is True, f"{identity}: evaluator scope")
        require(record.get("distance_to") == "VIEW_POINTS", f"{identity}: distance mode")
        require(close(float(record["success_distance_m"]), 0.10), f"{identity}: threshold")
        require(record.get("low_level_controller") == "Habitat GreedyGeodesicFollower", f"{identity}: controller")
        require(record.get("low_level_controller_is_oracle_navmesh_executor") is True, f"{identity}: disclosure")
        require(record.get("scan_before_every_decision") is True, f"{identity}: scan schedule")
        require(int(record["initial_scan_steps"]) == 12, f"{identity}: scan count")
        require(close(float(record["initial_scan_turn_degrees"]), 30.0), f"{identity}: scan angle")
        require(int(record["steps"]) <= 500, f"{identity}: step budget")
        require(int(record["steps"]) == len(record["action_trace"]), f"{identity}: trace length")

        for action in record["action_trace"]:
            require(action.get("goal_coordinates_used") is False, f"{identity}: action goal leak")
            if action["phase"] == "decision_scan":
                require(action.get("goal_category_used") is False, f"{identity}: scan category leak")
                require(action.get("navmesh_used") is False, f"{identity}: scan navmesh leak")
            elif action["phase"] == "follower":
                require(action.get("navmesh_used") is True, f"{identity}: follower not navmesh")

        for decision in record["decision_trace"]:
            require(decision.get("follower_input_source") == "snap(model_target_world, agent_island)", f"{identity}: follower source")
            require(decision.get("follower_uses_official_goal_coordinates") is False, f"{identity}: follower leak")
            require(int(decision["scan_view_count"]) == 12, f"{identity}: decision scan count")
            require(int(decision["goto_view_count"]) <= 6, f"{identity}: goto cap")
            details = decision["details"]
            active = bool(details.get("nav3r_point_branch_active"))
            require(active == (args.policy == "nav3r_zplusm_mtu3d"), f"{identity}: point branch")
            if args.policy == "nav3r_zplusm_mtu3d":
                require(
                    details.get("ptv3_spatial_query_locs_source")
                    == "explicit_aligned_ptv3_query_locs",
                    f"{identity}: spatial Adapter did not use aligned locations",
                )
                require(
                    details.get("nav3r_spatial_query_locs_source")
                    == "point_cache_synchronized_reference_camera",
                    f"{identity}: point/query reference pose mismatch",
                )
                require(
                    details.get("ptv3_point_memory_append_enabled") is False,
                    f"{identity}: unexpected point-memory append",
                )
                if details.get("ptv3_independent_point_memory_enabled") is True:
                    lora_audit = details.get("ptv3_point_memory_lora_audit") or {}
                    require(
                        lora_audit.get("layer_indices") == [2, 3],
                        f"{identity}: wrong MTU3D point-memory layers",
                    )
                    require(
                        int(lora_audit.get("lora_rank", -1)) == 8,
                        f"{identity}: wrong point-memory LoRA rank",
                    )
                    require(
                        lora_audit.get("point_tokens_appended_to_mv") is False,
                        f"{identity}: point tokens leaked into mv memory",
                    )
                else:
                    require(
                        details.get("ptv3_point_decision_residual_enabled") is True,
                        f"{identity}: spatial stop/explore residual disabled",
                    )
                    require(
                        details.get(
                            "ptv3_global_semantic_decision_residual_enabled"
                        )
                        is False,
                        f"{identity}: global semantic stop/explore residual enabled",
                    )
                if float(details.get("nav3r_ground_max_abs_delta", 0.0)) > 0.0:
                    totals["nonzero_ground_residual_decisions"] += 1
                if float(details.get("nav3r_decision_max_abs_delta", 0.0)) > 0.0:
                    totals["nonzero_stop_explore_residual_decisions"] += 1
            endpoint_errors.append(float(decision.get("follower_endpoint_error_m", 0.0)))

        scan_counts: dict[int, int] = {}
        for action in record["action_trace"]:
            if action["phase"] == "decision_scan":
                index = int(action["decision_index"])
                scan_counts[index] = scan_counts.get(index, 0) + 1
            update = action.get("point_cloud_update") or {}
            runtime = update.get("zplusm_runtime") or {}
            if runtime.get("zplusm_update_accepted") is True:
                totals["accepted_point_updates"] += 1
            elif runtime.get("zplusm_update_accepted") is False:
                totals["rejected_point_updates"] += 1
        require(
            all(scan_counts.get(index) == 12 for index in range(len(record["decision_trace"]))),
            f"{identity}: not exactly 12 scans per decision",
        )

        success = float(record["success"])
        stop = bool(record["stop_called"])
        final_dtg = float(record["final_dtg_m"])
        require(success in (0.0, 1.0), f"{identity}: non-binary success")
        require(bool(success) == bool(stop and final_dtg < 0.10), f"{identity}: success formula")
        shortest = float(record["initial_dtg_m"])
        path = float(record["path_length_m"])
        expected_spl = success * shortest / max(shortest, path)
        require(close(float(record["spl"]), expected_spl), f"{identity}: SPL formula")
        video = probe_video(Path(record["video"]))
        require(video["frames"] == int(record["video_frame_count"]), f"{identity}: video/action mismatch")
        videos.append(video)

        totals["steps"] += int(record["steps"])
        totals["decisions"] += int(record["decision_count"])
        totals["stops"] += int(stop)
        totals["successes"] += int(success)
        totals["collisions"] += int(record["collisions"])
        totals["follower_failures"] += int(record["termination_reason"] == "official_follower_failure")

    if args.policy == "nav3r_zplusm_mtu3d":
        require(
            totals["nonzero_ground_residual_decisions"] > 0,
            "grounding Adapter never changed a logit",
        )
        require(
            totals["nonzero_stop_explore_residual_decisions"] > 0,
            "spatial Adapter never changed a stop/explore logit",
        )

    payload = {
        "schema": "nav3r-hm3d-objectnav-mtu3d-ggf-audit/v18",
        "status": "pass",
        "policy": args.policy,
        "indices": indices,
        "totals": totals,
        "maximum_follower_endpoint_error_m": max(endpoint_errors or [0.0]),
        "videos": videos,
    }
    args.audit_json.parent.mkdir(parents=True, exist_ok=True)
    args.audit_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
