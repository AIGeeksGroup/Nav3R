#!/usr/bin/env python3
"""Audit HM3D episode poses against the navmesh used by the custom runner."""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np
from habitat_sim.agent import AgentState
from habitat_sim.utils.common import quat_from_coeffs


def load_runner(path: Path):
    spec = importlib.util.spec_from_file_location("nav3r_objectnav_runner", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import runner from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--indices", default="0,1")
    parser.add_argument("--gpu-index", type=int, default=0)
    args = parser.parse_args()

    runner = load_runner(args.runner.resolve())
    selection = json.loads(args.selection.read_text(encoding="utf-8"))["episodes"]
    indices = [int(value) for value in args.indices.split(",") if value.strip()]
    audits = []
    for index in indices:
        selected = selection[index]
        content = runner.load_gzip_json(Path(selected["content_path"]))
        episode = content["episodes"][int(selected["episode_index"])]
        scene, navmesh = runner.resolve_scene_assets(
            args.scene_root.resolve(), str(selected["scene_id"])
        )
        sim = runner.make_simulator(
            scene=scene,
            navmesh=navmesh,
            gpu_index=args.gpu_index,
            width=64,
            height=64,
            hfov_deg=79.0,
            scan_turn_degrees=30.0,
        )
        try:
            state = AgentState()
            state.position = np.asarray(episode["start_position"], dtype=np.float32)
            state.rotation = quat_from_coeffs(
                np.asarray(episode["start_rotation"], dtype=np.float32)
            )
            sim.get_agent(0).set_state(state, reset_sensors=True)
            official = np.asarray(
                sim.get_agent(0).get_state().position, dtype=np.float32
            )
            snapped = np.asarray(sim.pathfinder.snap_point(official), dtype=np.float32)
            sim.step("scan_turn_left")
            after_official_turn = np.asarray(
                sim.get_agent(0).get_state().position, dtype=np.float32
            )

            state.position = snapped
            sim.get_agent(0).set_state(state, reset_sensors=True)
            before_snapped_turn = np.asarray(
                sim.get_agent(0).get_state().position, dtype=np.float32
            )
            sim.step("scan_turn_left")
            after_snapped_turn = np.asarray(
                sim.get_agent(0).get_state().position, dtype=np.float32
            )
            audits.append(
                {
                    "selection_index": index,
                    "scene_id": str(selected["scene_id"]),
                    "episode_id": str(selected["episode_id"]),
                    "object_category": str(selected["object_category"]),
                    "scene_path": str(scene),
                    "navmesh_path": str(navmesh),
                    "pathfinder_loaded": bool(sim.pathfinder.is_loaded),
                    "official_start_xyz": official.tolist(),
                    "snapped_start_xyz": snapped.tolist(),
                    "snap_delta_xyz_m": (snapped - official).tolist(),
                    "snap_distance_m": float(np.linalg.norm(snapped - official)),
                    "official_start_is_navigable": bool(
                        sim.pathfinder.is_navigable(official)
                    ),
                    "snapped_start_is_navigable": bool(
                        sim.pathfinder.is_navigable(snapped)
                    ),
                    "turn_from_official_delta_xyz_m": (
                        after_official_turn - official
                    ).tolist(),
                    "turn_from_official_displacement_m": float(
                        np.linalg.norm(after_official_turn - official)
                    ),
                    "turn_from_snapped_delta_xyz_m": (
                        after_snapped_turn - before_snapped_turn
                    ).tolist(),
                    "turn_from_snapped_displacement_m": float(
                        np.linalg.norm(after_snapped_turn - before_snapped_turn)
                    ),
                }
            )
        finally:
            sim.close()
    print(json.dumps({"audits": audits}, indent=2))


if __name__ == "__main__":
    main()
