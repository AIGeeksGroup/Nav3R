#!/usr/bin/env python3
"""Compare first-step Habitat motion for ordinary and scan turn actions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import habitat_sim
import numpy as np
from habitat_sim.utils.common import quat_from_coeffs

from scripts.run_mtu3d_objectnav_ab import (
    load_gzip_json,
    make_simulator,
    resolve_scene_assets,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--selection-index", type=int, required=True)
    args = parser.parse_args()
    selected = json.loads(args.selection.read_text(encoding="utf-8"))["episodes"][
        args.selection_index
    ]
    content = load_gzip_json(Path(selected["content_path"]))
    episode = content["episodes"][int(selected["episode_index"])]
    scene, navmesh = resolve_scene_assets(args.scene_root, selected["scene_id"])
    start = np.asarray(episode["start_position"], dtype=np.float32)
    result = {
        "selection_index": args.selection_index,
        "identity_sha256": selected["identity_sha256"],
        "scene_id": selected["scene_id"],
        "start_position": start.astype(float).tolist(),
        "actions": {},
    }
    for action in ("turn_left", "scan_turn_left"):
        sim = make_simulator(
            scene=scene,
            navmesh=navmesh,
            gpu_index=0,
            width=64,
            height=64,
            hfov_deg=42.0,
            scan_turn_degrees=15.0,
        )
        try:
            state = habitat_sim.AgentState()
            state.position = start.copy()
            state.rotation = quat_from_coeffs(
                np.asarray(episode["start_rotation"], dtype=np.float32)
            )
            sim.get_agent(0).set_state(state, reset_sensors=True)
            before = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            sim.step(action)
            after = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            result["actions"][action] = {
                "before": before.astype(float).tolist(),
                "after": after.astype(float).tolist(),
                "displacement_m": float(np.linalg.norm(after - before)),
                "pathfinder_start_navigable": bool(sim.pathfinder.is_navigable(start)),
                "snapped_start": np.asarray(
                    sim.pathfinder.snap_point(start), dtype=np.float32
                ).astype(float).tolist(),
            }
        finally:
            sim.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
