#!/usr/bin/env python3
"""Evaluator-only geodesic audit of MTU3D object waypoints.

Official goal viewpoints and the Habitat navmesh are used only after the run
to distinguish semantic waypoint failure from sensor-only controller failure.
They are never returned to the navigation policy.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from run_mtu3d_objectnav_ab import (
    episode_goal_positions,
    geodesic_distance,
    load_gzip_json,
    make_simulator,
    resolve_scene_assets,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = {
        item["identity_sha256"]: item for item in selection["episodes"]
    }
    episodes: list[dict[str, Any]] = []
    for record in read_jsonl(args.record):
        item = selected[record["identity_sha256"]]
        content = load_gzip_json(Path(item["content_path"]))
        episode = content["episodes"][int(item["episode_index"])]
        goals = episode_goal_positions(content, episode)
        scene, navmesh = resolve_scene_assets(args.scene_root, item["scene_id"])
        sim = make_simulator(
            scene=scene,
            navmesh=navmesh,
            gpu_index=args.gpu_index,
            width=480,
            height=640,
            hfov_deg=42.0,
        )
        try:
            start = np.asarray(episode["start_position"], dtype=np.float32)
            island_index = sim.pathfinder.get_island(start)
            waypoints: list[dict[str, Any]] = []
            for decision in record["decision_trace"]:
                if not bool(decision["is_object_target"]):
                    continue
                target = np.asarray(decision["target_world"], dtype=np.float32)
                snapped = np.asarray(
                    sim.pathfinder.snap_point(
                        target, island_index=island_index
                    ),
                    dtype=np.float32,
                )
                snap_distance = float(np.linalg.norm(snapped - target))
                target_dtg = (
                    geodesic_distance(sim.pathfinder, snapped, goals)
                    if np.all(np.isfinite(snapped))
                    else float("inf")
                )
                waypoints.append(
                    {
                        "step": int(decision["step"]),
                        "target_world": target.astype(float).tolist(),
                        "same_island_snap_distance_m": snap_distance,
                        "snapped_waypoint_to_official_goal_dtg_m": target_dtg,
                        "object_confirmation_count": int(
                            decision["object_confirmation_count"]
                        ),
                    }
                )
            finite = [
                row
                for row in waypoints
                if math.isfinite(
                    row["snapped_waypoint_to_official_goal_dtg_m"]
                )
            ]
            best = min(
                finite,
                key=lambda row: row["snapped_waypoint_to_official_goal_dtg_m"],
                default=None,
            )
            episodes.append(
                {
                    "identity_sha256": record["identity_sha256"],
                    "category": record["object_category"],
                    "policy_received_goal_coordinates": bool(
                        record["official_goal_coordinates_passed_to_policy"]
                    ),
                    "object_waypoint_count": len(waypoints),
                    "best_object_waypoint": best,
                    "object_waypoints": waypoints,
                }
            )
        finally:
            sim.close()
    payload = {
        "schema": "nav3r-mtu3d-object-waypoint-evaluator-only-audit/v1",
        "goal_coordinates_used_only_posthoc": True,
        "episodes": episodes,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

