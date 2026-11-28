#!/usr/bin/env python3
"""Fail-closed audit for HM3D ObjectNav MTU3D/Nav3R records and videos."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any


POLICIES = ("mtu3d_baseline", "nav3r_zplusm_mtu3d")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES, required=True)
    parser.add_argument(
        "--indices",
        default="",
        help="optional comma-separated frozen-selection indices for staged audit",
    )
    parser.add_argument("--initial-scan-turns", type=int, default=0)
    parser.add_argument("--initial-scan-turn-degrees", type=float, default=15.0)
    parser.add_argument("--reconstruction-window-views", type=int, default=2)
    parser.add_argument("--observation-window-views", type=int, default=8)
    parser.add_argument("--maximum-navmesh-snap-m", type=float, default=1.0e-4)
    parser.add_argument("--audit-json", type=Path)
    return parser.parse_args()


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if line.strip():
                    try:
                        records.append(json.loads(line))
                    except json.JSONDecodeError as error:
                        raise RuntimeError(f"invalid JSONL {path}:{line_number}") from error
    return records


def probe_video(path: Path) -> dict[str, Any]:
    ffprobe = shutil.which("ffprobe") or str(Path(sys.executable).parent / "ffprobe")
    if not Path(ffprobe).is_file():
        raise RuntimeError("ffprobe is required for video audit")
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
    payload = json.loads(completed.stdout)
    streams = payload.get("streams", [])
    if len(streams) != 1:
        raise RuntimeError(f"video does not contain exactly one video stream: {path}")
    stream = streams[0]
    packets = int(stream.get("nb_read_packets", 0))
    if packets < 1:
        raise RuntimeError(f"video has no readable packets: {path}")
    return {
        "path": str(path),
        "bytes": path.stat().st_size,
        "codec": stream.get("codec_name"),
        "width": int(stream.get("width", 0)),
        "height": int(stream.get("height", 0)),
        "packets": packets,
        "duration": stream.get("duration"),
    }


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selection_episodes = selection["episodes"]
    requested_indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(selection_episodes)))
    )
    if (
        len(requested_indices) != len(set(requested_indices))
        or any(index < 0 or index >= len(selection_episodes) for index in requested_indices)
    ):
        raise ValueError("audit indices must be unique and within the frozen selection")
    expected_ids = [
        selection_episodes[index]["identity_sha256"] for index in requested_indices
    ]
    if len(expected_ids) != len(set(expected_ids)):
        raise RuntimeError("selection identities are not unique")
    if selection.get("requires_start_on_navmesh") is not True:
        raise RuntimeError("selection does not require navmesh-aligned starts")
    if selection.get("requires_at_least_one_goal_viewpoint_on_navmesh") is not True:
        raise RuntimeError("selection does not require an aligned goal viewpoint")
    if selection.get("filters_off_navmesh_goal_viewpoints_for_evaluation") is not True:
        raise RuntimeError("selection does not filter off-navmesh evaluation goals")
    if selection.get("schema") != "nav3r-hm3d-objectnav-selection/v3":
        raise RuntimeError("selection schema does not include the v4 navmesh gate")
    if float(selection.get("maximum_navmesh_snap_m", math.inf)) > args.maximum_navmesh_snap_m:
        raise RuntimeError("selection navmesh threshold is weaker than the audit threshold")
    for episode in selection["episodes"]:
        start_snap_distance = float(
            episode.get("start_navmesh_snap_distance_m_audit", math.inf)
        )
        goal_snap_distance = float(
            episode.get("goal_navmesh_snap_distance_min_m_audit", math.inf)
        )
        if (
            not math.isfinite(start_snap_distance)
            or start_snap_distance > args.maximum_navmesh_snap_m
        ):
            raise RuntimeError("selection contains an off-navmesh start")
        if (
            not math.isfinite(goal_snap_distance)
            or goal_snap_distance > args.maximum_navmesh_snap_m
        ):
            raise RuntimeError("selection contains no aligned goal viewpoint")
        total_goal_count = int(episode.get("official_goal_viewpoint_count_audit", 0))
        aligned_goal_count = int(
            episode.get("navmesh_aligned_official_goal_viewpoint_count_audit", 0)
        )
        if not 1 <= aligned_goal_count <= total_goal_count:
            raise RuntimeError("selection goal-viewpoint counts are invalid")

    record_paths = sorted(args.output_root.glob(f"records_{args.policy}_*.jsonl"))
    records = read_jsonl(record_paths)
    observed_ids = [record.get("identity_sha256") for record in records]
    if len(records) != len(expected_ids) or set(observed_ids) != set(expected_ids):
        raise RuntimeError(
            f"pairing incomplete for {args.policy}: {len(records)}/{len(expected_ids)}"
        )
    if len(observed_ids) != len(set(observed_ids)):
        raise RuntimeError(f"duplicate identities found for {args.policy}")

    metric_keys = (
        "success", "spl", "soft_spl", "initial_dtg_m", "final_dtg_m",
        "path_length_m", "collision_per_action_rate", "runtime_seconds",
    )
    decision_count = 0
    active_count = 0
    zplusm_error_count = 0
    grounding_effect_count = 0
    grounding_argmax_changed_count = 0
    grounding_delta_max = 0.0
    scan_accepted_update_count = 0
    scan_rejected_update_count = 0
    decision_rejected_update_count = 0
    videos: list[dict[str, Any]] = []
    for record in records:
        if record.get("status") != "complete" or record.get("policy") != args.policy:
            raise RuntimeError("record status/policy mismatch")
        if record.get("official_goal_coordinates_passed_to_policy") is not False:
            raise RuntimeError("goal coordinates were passed to policy")
        if record.get("oracle_shortest_path_controller_used") is not False:
            raise RuntimeError("oracle shortest-path controller was used")
        runtime_start_snap = float(
            record.get("official_start_navmesh_snap_distance_m", math.inf)
        )
        runtime_goal_snap = float(
            record.get("official_goal_navmesh_snap_distance_min_m", math.inf)
        )
        if (
            not math.isfinite(runtime_start_snap)
            or runtime_start_snap > args.maximum_navmesh_snap_m
        ):
            raise RuntimeError("runtime start was not aligned with the navmesh")
        if (
            not math.isfinite(runtime_goal_snap)
            or runtime_goal_snap > args.maximum_navmesh_snap_m
        ):
            raise RuntimeError("runtime found no aligned goal viewpoint")
        runtime_total_goal_count = int(record.get("official_goal_viewpoint_count", 0))
        runtime_aligned_goal_count = int(
            record.get("navmesh_aligned_official_goal_viewpoint_count", 0)
        )
        if not 1 <= runtime_aligned_goal_count <= runtime_total_goal_count:
            raise RuntimeError("runtime goal-viewpoint counts are invalid")
        if record.get(
            "evaluation_uses_only_navmesh_aligned_official_goal_viewpoints"
        ) is not True:
            raise RuntimeError("runtime evaluation did not filter off-navmesh goals")
        if int(record.get("initial_scan_steps", 0)) != args.initial_scan_turns:
            raise RuntimeError("initial scan step count mismatch")
        if args.initial_scan_turns:
            if record.get("initial_scan_action") != "TURN_LEFT":
                raise RuntimeError("initial scan action mismatch")
            if float(record.get("initial_scan_turn_degrees", 0.0)) != args.initial_scan_turn_degrees:
                raise RuntimeError("initial scan turn angle mismatch")
            if float(record.get("initial_scan_full_rotation_degrees", 0.0)) != 360.0:
                raise RuntimeError("initial scan is not a full 360-degree rotation")
            if record.get("initial_scan_uses_goal_category") is not False:
                raise RuntimeError("initial scan used the goal category")
            if record.get("initial_scan_uses_goal_coordinates") is not False:
                raise RuntimeError("initial scan used goal coordinates")
            if record.get("initial_scan_consumes_step_budget") is not True:
                raise RuntimeError("initial scan did not consume the step budget")
            if record.get("initial_scan_collects_multiview_rgbd") is not True:
                raise RuntimeError("initial scan did not collect multiview RGB-D")
            expected_updates = max(
                0, args.initial_scan_turns - args.reconstruction_window_views + 1
            )
            if int(record.get("initial_scan_geometry_update_requests", -1)) != expected_updates:
                raise RuntimeError("initial scan geometry update count mismatch")
            expected_point_cloud = args.policy == "nav3r_zplusm_mtu3d"
            if record.get("initial_scan_builds_cumulative_point_cloud") is not expected_point_cloud:
                raise RuntimeError("initial scan point-cloud provenance mismatch")
            successful_updates = int(
                record.get("initial_scan_successful_point_updates", -1)
            )
            scan_updates = [
                action.get("scan_update")
                for action in record["action_trace"][: args.initial_scan_turns]
                if action.get("scan_update") is not None
            ]
            accepted_updates = sum(
                bool((update.get("zplusm_runtime") or {}).get(
                    "zplusm_update_accepted", True
                )) and bool(update.get("point_branch_active"))
                for update in scan_updates
            ) if expected_point_cloud else 0
            rejected_updates = sum(
                not bool((update.get("zplusm_runtime") or {}).get(
                    "zplusm_update_accepted", True
                ))
                for update in scan_updates
            ) if expected_point_cloud else 0
            if successful_updates != accepted_updates:
                raise RuntimeError("initial scan accepted-point-update count mismatch")
            if int(record.get("initial_scan_rejected_point_updates", 0)) != rejected_updates:
                raise RuntimeError("initial scan rejected-point-update count mismatch")
            if expected_point_cloud and accepted_updates < 1:
                raise RuntimeError("initial scan produced no quality-gated point update")
            scan_accepted_update_count += accepted_updates
            scan_rejected_update_count += rejected_updates
            if int(record.get("zplusm_reconstruction_window_views", 0)) != args.reconstruction_window_views:
                raise RuntimeError("ZPlusM reconstruction window mismatch")
            if record.get("online_redecision_every_primitive_step") is not False:
                raise RuntimeError("scan actions were incorrectly treated as model decisions")
            if record.get("online_redecision_every_post_scan_primitive_step") is not True:
                raise RuntimeError("post-scan decision interval is not one primitive step")
        elif record.get("online_redecision_every_primitive_step") is not True:
            raise RuntimeError("online decision interval is not one primitive step")
        if int(record["steps"]) != len(record["action_trace"]):
            raise RuntimeError("action trace length mismatch")
        if int(record["decision_count"]) != len(record["decision_trace"]):
            raise RuntimeError("decision trace length mismatch")
        for key in metric_keys:
            if not math.isfinite(float(record[key])):
                raise RuntimeError(f"non-finite metric {key}")
        if [int(action["step"]) for action in record["action_trace"]] != list(
            range(len(record["action_trace"]))
        ):
            raise RuntimeError("action trace steps are not contiguous from zero")
        scan_trace = record["action_trace"][: args.initial_scan_turns]
        navigation_trace = record["action_trace"][args.initial_scan_turns :]
        for scan_index, action in enumerate(scan_trace):
            if (
                action.get("phase") != "initial_scan"
                or action.get("action") != "TURN_LEFT"
                or action.get("fixed_protocol_action") is not True
                or action.get("goal_category_used") is not False
                or action.get("goal_coordinates_used") is not False
                or action.get("collision") is not False
                or action.get("rgbd_observation_recorded") is not True
                or not math.isfinite(float(action.get("displacement_m", math.inf)))
                or abs(float(action.get("displacement_m", math.inf))) > args.maximum_navmesh_snap_m
            ):
                raise RuntimeError("invalid or target-dependent scan action")
            update_expected = scan_index >= args.reconstruction_window_views - 1
            if action.get("point_cloud_update_requested") is not update_expected:
                raise RuntimeError("scan point-update request schedule mismatch")
            update = action.get("scan_update")
            if update_expected:
                if not isinstance(update, dict):
                    raise RuntimeError("missing target-free scan update response")
                if update.get("navigation_decision_invoked") is not False:
                    raise RuntimeError("navigation decision was invoked during scan")
                if update.get("goal_category_used") is not False:
                    raise RuntimeError("scan reconstruction used goal category")
                if update.get("goal_coordinates_used") is not False:
                    raise RuntimeError("scan reconstruction used goal coordinates")
                if update.get("zplusm_error"):
                    raise RuntimeError("scan reconstruction contains a ZPlusM error")
                if args.policy == "nav3r_zplusm_mtu3d":
                    runtime = update.get("zplusm_runtime") or {}
                    if int(runtime.get("zplusm_input_views", 0)) != args.reconstruction_window_views:
                        raise RuntimeError("scan ZPlusM input is not the frozen overlap window")
                    accepted = bool(runtime.get("zplusm_update_accepted", True))
                    active = update.get("point_branch_active") is True
                    if accepted:
                        if not active:
                            raise RuntimeError("accepted scan update left point branch inactive")
                        if runtime.get("zplusm_update_rejected_reason"):
                            raise RuntimeError("accepted scan update has a rejection reason")
                    else:
                        if not runtime.get("zplusm_update_rejected_reason"):
                            raise RuntimeError("rejected scan update has no auditable reason")
                        candidate_voxels = int(
                            runtime.get("candidate_ptv3_trusted_voxels", 0)
                        )
                        if candidate_voxels < 0:
                            raise RuntimeError("rejected scan update has invalid voxel count")
                    if active and int(runtime.get("ptv3_trusted_voxels", 0)) < int(
                        runtime.get("ptv3_minimum_trusted_voxels", 128)
                    ):
                        raise RuntimeError("active scan point cache is below the PTv3 safety floor")
                elif update.get("point_branch_active") is not False:
                    raise RuntimeError("baseline activated a point branch during scan")
            elif update is not None:
                raise RuntimeError("unexpected point update during scan warm-up")
        if (
            args.policy == "nav3r_zplusm_mtu3d"
            and args.initial_scan_turns
            and scan_trace[-1]["scan_update"].get("point_branch_active") is not True
        ):
            raise RuntimeError("no cumulative point cache is active after the initial scan")
        if any(action.get("phase") != "navigation" for action in navigation_trace):
            raise RuntimeError("non-navigation action found after initial scan")
        for decision_index, decision in enumerate(record["decision_trace"]):
            decision_count += 1
            if decision.get("phase") != "navigation":
                raise RuntimeError("model decision occurred during initial scan")
            if int(decision["step"]) < args.initial_scan_turns:
                raise RuntimeError("model decision step precedes completion of scan")
            if decision_index == 0 and args.initial_scan_turns:
                expected_views = min(
                    args.initial_scan_turns + 1, args.observation_window_views
                )
                if int(decision.get("observation_window_views", 0)) != expected_views:
                    raise RuntimeError("first model decision did not use multiview RGB-D")
            details = decision.get("details", {})
            active = bool(details.get("nav3r_point_branch_active"))
            active_count += int(active)
            zplusm_error_count += int(bool(decision.get("zplusm_error")))
            if args.policy == "nav3r_zplusm_mtu3d":
                if not active:
                    raise RuntimeError("Nav3R point branch inactive in a formal decision")
                if decision.get("zplusm_error"):
                    raise RuntimeError("ZPlusM error found in a formal decision")
                runtime = decision.get("zplusm_runtime") or {}
                if int(runtime.get("zplusm_input_views", 0)) != args.reconstruction_window_views:
                    raise RuntimeError("decision ZPlusM input window mismatch")
                accepted = bool(runtime.get("zplusm_update_accepted", True))
                if not accepted:
                    decision_rejected_update_count += 1
                    if not runtime.get("zplusm_update_rejected_reason"):
                        raise RuntimeError("rejected decision update has no auditable reason")
                if int(runtime.get("ptv3_trusted_voxels", 0)) < int(
                    runtime.get("ptv3_minimum_trusted_voxels", 128)
                ):
                    raise RuntimeError("decision point update is below the PTv3 safety floor")
                if bool(details.get("ptv3_point_memory_append_enabled")):
                    raise RuntimeError("point-memory append was unexpectedly enabled")
                if bool(details.get("ptv3_point_decision_residual_enabled")):
                    raise RuntimeError("point decision residual was unexpectedly enabled")
                ground_delta = float(
                    details.get("nav3r_ground_max_abs_delta", math.nan)
                )
                if not math.isfinite(ground_delta) or ground_delta < 0.0:
                    raise RuntimeError("missing or invalid point-grounding delta")
                grounding_effect_count += int(ground_delta > 1.0e-12)
                grounding_argmax_changed_count += int(
                    details.get("nav3r_ground_argmax_equal") is False
                )
                grounding_delta_max = max(grounding_delta_max, ground_delta)
        video = Path(record["video"])
        if not video.is_file() or video.stat().st_size <= 1024:
            raise RuntimeError(f"missing or truncated video: {video}")
        video_audit = probe_video(video)
        if int(video_audit["packets"]) != int(record["steps"]):
            raise RuntimeError("video packet count does not equal recorded action count")
        videos.append(video_audit)

    provenance_paths = sorted(args.output_root.glob(f"provenance_{args.policy}_*.json"))
    if not provenance_paths:
        raise RuntimeError("no provenance files found")
    for path in provenance_paths:
        provenance = json.loads(path.read_text(encoding="utf-8"))
        ready = provenance["worker_ready"]
        if provenance.get("selection_sha256") != selection["selection_sha256"]:
            raise RuntimeError(f"selection hash mismatch in {path}")
        if provenance.get("official_goal_coordinates_passed_to_policy") is not False:
            raise RuntimeError(f"goal-coordinate provenance violation in {path}")
        if provenance.get("oracle_shortest_path_controller_used") is not False:
            raise RuntimeError(f"oracle provenance violation in {path}")
        if int(provenance.get("initial_scan_steps", 0)) != args.initial_scan_turns:
            raise RuntimeError(f"initial scan provenance mismatch in {path}")
        if args.initial_scan_turns:
            if provenance.get("initial_scan_uses_goal_category") is not False:
                raise RuntimeError(f"scan category provenance violation in {path}")
            if provenance.get("initial_scan_uses_goal_coordinates") is not False:
                raise RuntimeError(f"scan coordinate provenance violation in {path}")
            if provenance.get("initial_scan_consumes_step_budget") is not True:
                raise RuntimeError(f"scan budget provenance violation in {path}")
            if provenance.get("initial_scan_collects_multiview_rgbd") is not True:
                raise RuntimeError(f"scan RGB-D provenance violation in {path}")
            if float(provenance.get("initial_scan_turn_degrees", 0.0)) != args.initial_scan_turn_degrees:
                raise RuntimeError(f"scan angle provenance violation in {path}")
            if int(provenance.get("zplusm_reconstruction_window_views", 0)) != args.reconstruction_window_views:
                raise RuntimeError(f"reconstruction-window provenance violation in {path}")
            if provenance.get("online_redecision_every_post_scan_primitive_step") is not True:
                raise RuntimeError(f"post-scan decision provenance violation in {path}")
        if ready.get("checkpoint_report", {}).get("strict_original_coverage") is not True:
            raise RuntimeError(f"MTU3D checkpoint coverage failed in {path}")
        if args.policy == "mtu3d_baseline":
            if ready.get("point_branch") or ready.get("adapter_used"):
                raise RuntimeError(f"baseline unexpectedly used point branch/adapter in {path}")
        elif not ready.get("point_branch") or not ready.get("adapter_used"):
            raise RuntimeError(f"Nav3R point branch/adapter missing in {path}")

    payload = {
        "schema": "nav3r-hm3d-objectnav-output-audit/v1",
        "status": "pass",
        "policy": args.policy,
        "selection_sha256": selection["selection_sha256"],
        "selection_indices": requested_indices,
        "episode_count": len(records),
        "unique_identity_count": len(set(observed_ids)),
        "record_files": [str(path) for path in record_paths],
        "provenance_files": [str(path) for path in provenance_paths],
        "decision_count": decision_count,
        "point_branch_active_count": active_count,
        "zplusm_error_count": zplusm_error_count,
        "grounding_nonzero_effect_count": grounding_effect_count,
        "grounding_argmax_changed_count": grounding_argmax_changed_count,
        "grounding_max_abs_delta": grounding_delta_max,
        "scan_accepted_update_count": scan_accepted_update_count,
        "scan_rejected_update_count": scan_rejected_update_count,
        "decision_rejected_update_count": decision_rejected_update_count,
        "videos": videos,
        "official_goal_coordinates_passed_to_policy": False,
        "oracle_shortest_path_controller_used": False,
        "initial_scan_steps": args.initial_scan_turns,
        "initial_scan_turn_degrees": args.initial_scan_turn_degrees,
        "zplusm_reconstruction_window_views": args.reconstruction_window_views,
        "initial_scan_uses_goal_category": False,
        "initial_scan_uses_goal_coordinates": False,
        "initial_scan_consumes_step_budget": bool(args.initial_scan_turns),
    }
    if args.policy == "nav3r_zplusm_mtu3d" and grounding_effect_count == 0:
        raise RuntimeError(
            "point branch never changed candidate grounding logits"
        )
    if args.audit_json:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
