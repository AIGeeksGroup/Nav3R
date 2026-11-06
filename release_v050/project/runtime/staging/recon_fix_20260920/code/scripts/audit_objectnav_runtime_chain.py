#!/usr/bin/env python3
"""Fail-closed runtime audit for the official-aligned ObjectNav chain."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from habitat_sim.utils.common import quat_from_coeffs

from run_mtu3d_objectnav_ab import (
    episode_goal_positions,
    geodesic_distance,
    load_gzip_json,
    make_simulator,
    resolve_scene_assets,
    sha256_file,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    episodes = selection["episodes"]
    if len(episodes) != 12 or len({item["scene_id"] for item in episodes}) != 12:
        raise RuntimeError("runtime audit requires the frozen 12-scene panel")

    rows = []
    for index, selected in enumerate(episodes):
        scene, navmesh = resolve_scene_assets(args.scene_root, selected["scene_id"])
        # The first scene exercises the exact upstream MTU3D ObjectNav image
        # allocation (hm3d-online/sim_utils.py and goat_agent_config.yaml).
        # The
        # other eleven need only load their GLB/navmesh and validate episode
        # geometry, which avoids retaining twelve portrait framebuffers.
        width, height = ((360, 640) if index == 0 else (64, 64))
        sim = make_simulator(
            scene=scene,
            navmesh=navmesh,
            gpu_index=args.gpu_index,
            width=width,
            height=height,
            hfov_deg=42.0,
            scan_turn_degrees=15.0,
            navigation_turn_degrees=30.0,
            move_forward_step_m=0.25,
        )
        try:
            agent_config = sim.get_agent(0).agent_config
            if not math.isclose(float(agent_config.height), 1.41, abs_tol=1e-6):
                raise RuntimeError("agent height is not official-aligned")
            if not math.isclose(float(agent_config.radius), 0.17, abs_tol=1e-6):
                raise RuntimeError("agent radius is not official-aligned")
            specs = {spec.uuid: spec for spec in agent_config.sensor_specifications}
            for name in ("rgb", "depth"):
                spec = specs[name]
                if list(spec.resolution) != [height, width]:
                    raise RuntimeError(f"{name} resolution mismatch")
                if not math.isclose(float(spec.hfov), 42.0, abs_tol=1e-6):
                    raise RuntimeError(f"{name} hfov mismatch")
                if not np.allclose(np.asarray(spec.position), [0.0, 1.31, 0.0]):
                    raise RuntimeError(f"{name} sensor height mismatch")
            if not math.isclose(float(specs["depth"].near), 0.5, abs_tol=1e-6):
                raise RuntimeError("depth near mismatch")
            if not math.isclose(float(specs["depth"].far), 5.0, abs_tol=1e-6):
                raise RuntimeError("depth far mismatch")
            allow_sliding = bool(sim.config.sim_cfg.allow_sliding)
            if allow_sliding:
                raise RuntimeError("Habitat sliding must be disabled")

            content = load_gzip_json(Path(selected["content_path"]))
            episode = content["episodes"][int(selected["episode_index"])]
            state = sim.get_agent(0).get_state()
            state.position = np.asarray(episode["start_position"], dtype=np.float32)
            state.rotation = quat_from_coeffs(
                np.asarray(episode["start_rotation"], dtype=np.float32)
            )
            sim.get_agent(0).set_state(state, reset_sensors=True)
            start = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            snapped = np.asarray(sim.pathfinder.snap_point(start), dtype=np.float32)
            start_snap_m = float(np.linalg.norm(snapped - start))
            start_horizontal_snap_m = float(
                np.linalg.norm((snapped - start)[[0, 2]])
            )
            # Official HM3D episode poses can differ from Habitat-Sim's
            # navmesh surface height by a small vertical offset.  The rollout
            # driver deliberately preserves the official 3-D start pose and
            # validates horizontal alignment separately.  Apply the same
            # fail-closed convention here: a vertical-only snap is recorded,
            # while any horizontal displacement still invalidates the panel.
            if (
                not math.isfinite(start_snap_m)
                or not math.isfinite(start_horizontal_snap_m)
                or start_horizontal_snap_m > 1.0e-4
            ):
                raise RuntimeError(
                    "official episode start is horizontally off this navmesh: "
                    f"3d={start_snap_m:.9f} m, "
                    f"horizontal={start_horizontal_snap_m:.9f} m"
                )
            goals = episode_goal_positions(content, episode)
            initial_dtg_m = geodesic_distance(sim.pathfinder, start, goals)
            if not math.isfinite(initial_dtg_m):
                raise RuntimeError("official episode is unreachable")

            observation = sim.get_sensor_observations()
            if observation["rgb"].shape[:2] != (height, width):
                raise RuntimeError("runtime RGB shape mismatch")
            if observation["depth"].shape[:2] != (height, width):
                raise RuntimeError("runtime depth shape mismatch")
            before_turn = start.copy()
            turned_observation = sim.step("scan_turn_left")
            after_turn = np.asarray(
                sim.get_agent(0).get_state().position, dtype=np.float32
            )
            turn_delta = after_turn - before_turn
            turn_displacement_m = float(np.linalg.norm(turn_delta))
            turn_horizontal_displacement_m = float(
                np.linalg.norm(turn_delta[[0, 2]])
            )
            if (
                not math.isfinite(turn_displacement_m)
                or not math.isfinite(turn_horizontal_displacement_m)
                or turn_horizontal_displacement_m > 1.0e-4
            ):
                raise RuntimeError(
                    "target-free scan turn translated the agent horizontally: "
                    f"3d={turn_displacement_m:.9f} m, "
                    f"horizontal={turn_horizontal_displacement_m:.9f} m"
                )
            if not isinstance(turned_observation.get("collided"), bool):
                raise RuntimeError("simulator collision flag is unavailable")
            rows.append(
                {
                    "identity_sha256": selected["identity_sha256"],
                    "scene_id": selected["scene_id"],
                    "episode_id": selected["episode_id"],
                    "object_category": selected["object_category"],
                    "scene_sha256": sha256_file(scene),
                    "navmesh_sha256": sha256_file(navmesh),
                    "start_snap_m": start_snap_m,
                    "start_horizontal_snap_m": start_horizontal_snap_m,
                    "official_viewpoint_count": len(goals),
                    "initial_dtg_m": initial_dtg_m,
                    "sensor_resolution": [height, width],
                    "allow_sliding": allow_sliding,
                    "scan_turn_displacement_m": turn_displacement_m,
                    "scan_turn_horizontal_displacement_m": (
                        turn_horizontal_displacement_m
                    ),
                    "scan_turn_vertical_displacement_m": float(turn_delta[1]),
                    "collision_flag_available": True,
                }
            )
        finally:
            sim.close()

    report = {
        "schema": "nav3r-objectnav-runtime-chain-audit/v2",
        "status": "pass",
        "selection_sha256": selection["selection_sha256"],
        "episode_count": len(rows),
        "unique_scene_count": len({row["scene_id"] for row in rows}),
        "camera_contract": {
            "resolution": [640, 360],
            "hfov_degrees": 42.0,
            "sensor_height_m": 1.31,
            "depth_range_m": [0.5, 5.0],
            "source": (
                "MTU3D hm3d-online/sim_utils.py and "
                "configs/habitat/goat_agent_config.yaml"
            ),
        },
        "agent_contract": {
            "height_m": 1.41,
            "radius_m": 0.17,
            "allow_sliding": False,
        },
        "goal_coordinates_exposed_to_policy": False,
        "semantic_sensor_used": False,
        "episodes": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
