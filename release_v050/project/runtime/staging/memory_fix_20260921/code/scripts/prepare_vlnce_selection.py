#!/usr/bin/env python3
"""Prepare a deterministic, navmesh-audited official R2R VLN-CE selection."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import numpy as np

from run_mtu3d_objectnav_ab import (
    canonical_sha,
    geodesic_distance,
    horizontal_distance,
    make_simulator,
    resolve_scene_assets,
    vlnce_instruction_text,
    vlnce_reference_path,
    write_json,
)


def load_dataset(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def scene_key(scene_id: str) -> str:
    normalized = str(scene_id).replace("\\", "/")
    return Path(normalized).stem


def identity(split: str, episode_index: int, episode: dict[str, Any]) -> str:
    return canonical_sha(
        {
            "dataset": "official VLN-CE R2R",
            "split": split,
            "episode_index": int(episode_index),
            "episode_id": str(episode.get("episode_id", episode_index)),
            "trajectory_id": str(episode.get("trajectory_id", "")),
            "scene_id": str(episode["scene_id"]),
            "instruction_text": vlnce_instruction_text(episode),
        }
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--split", required=True)
    parser.add_argument("--episode-count", type=int, required=True)
    parser.add_argument("--maximum-episodes-per-scene", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20260816)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-selection", type=Path, action="append", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.dataset = args.dataset.resolve()
    args.scene_root = args.scene_root.resolve()
    if args.episode_count < 1 or args.maximum_episodes_per_scene < 1:
        raise ValueError("episode count and per-scene cap must be positive")
    payload = load_dataset(args.dataset)
    episodes = payload.get("episodes") or []
    excluded = set()
    exclusion_hashes = []
    for path in args.exclude_selection:
        value = json.loads(path.read_text(encoding="utf-8"))
        excluded.update(str(row["identity_sha256"]) for row in value["episodes"])
        exclusion_hashes.append(hashlib.sha256(path.read_bytes()).hexdigest())

    by_scene: dict[str, list[dict[str, Any]]] = {}
    for index, episode in enumerate(episodes):
        instruction = vlnce_instruction_text(episode)
        reference = vlnce_reference_path(episode)
        goals = episode.get("goals") or []
        if len(goals) != 1 or "position" not in goals[0]:
            continue
        row = {
            "identity_sha256": identity(args.split, index, episode),
            "scene_id": str(episode["scene_id"]),
            "scene_key": scene_key(str(episode["scene_id"])),
            "episode_index": int(index),
            "episode_id": str(episode.get("episode_id", index)),
            "trajectory_id": str(episode.get("trajectory_id", "")),
            "instruction_sha256": hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
            "instruction_word_count": len(instruction.split()),
            "reference_path_point_count": len(reference),
            "content_path": str(args.dataset),
        }
        if row["identity_sha256"] in excluded:
            continue
        by_scene.setdefault(row["scene_key"], []).append(row)

    for scene, rows in by_scene.items():
        rows.sort(
            key=lambda row: hashlib.sha256(
                f"{args.seed}|{scene}|{row['identity_sha256']}".encode("utf-8")
            ).hexdigest()
        )
    scene_order = sorted(
        by_scene,
        key=lambda scene: hashlib.sha256(
            f"{args.seed}|scene|{scene}".encode("utf-8")
        ).hexdigest(),
    )

    valid_by_scene: dict[str, list[dict[str, Any]]] = {}
    for scene_offset, scene_key_value in enumerate(scene_order):
        print(
            json.dumps(
                {
                    "type": "vlnce_selection_scene_progress",
                    "scene_index": scene_offset,
                    "scene_count": len(scene_order),
                    "scene_id": scene_key_value,
                }
            ),
            flush=True,
        )
        rows = by_scene[scene_key_value]
        scene, navmesh = resolve_scene_assets(args.scene_root, rows[0]["scene_id"])
        sim = make_simulator(
            scene=scene,
            navmesh=navmesh,
            gpu_index=args.gpu_index,
            width=64,
            height=64,
            hfov_deg=90.0,
            navigation_turn_degrees=15.0,
            allow_sliding=True,
        )
        try:
            accepted = []
            for row in rows:
                episode = episodes[row["episode_index"]]
                start = np.asarray(episode["start_position"], dtype=np.float32)
                goal = [float(value) for value in episode["goals"][0]["position"]]
                snapped = np.asarray(sim.pathfinder.snap_point(start), dtype=np.float32)
                snap_3d = float(np.linalg.norm(snapped - start))
                snap_horizontal = horizontal_distance(snapped, start)
                distance = geodesic_distance(sim.pathfinder, start, [goal])
                if (
                    not np.isfinite(snapped).all()
                    or not sim.pathfinder.is_navigable(start)
                    or not math.isfinite(distance)
                    or not math.isfinite(snap_horizontal)
                ):
                    continue
                audited = dict(row)
                audited.update(
                    {
                        "runtime_initial_dtg_m_audit": float(distance),
                        "metadata_initial_dtg_m": float(
                            (episode.get("info") or {}).get("geodesic_distance", distance)
                        ),
                        "start_navmesh_snap_distance_m_audit": snap_3d,
                        "start_navmesh_horizontal_snap_distance_m_audit": snap_horizontal,
                        "goal_radius_m": float(episode["goals"][0].get("radius", 3.0)),
                    }
                )
                accepted.append(audited)
                if len(accepted) >= args.maximum_episodes_per_scene:
                    break
            valid_by_scene[scene_key_value] = accepted
        finally:
            sim.close()

    selection = []
    for offset in range(args.maximum_episodes_per_scene):
        for scene in scene_order:
            rows = valid_by_scene.get(scene, [])
            if offset < len(rows):
                selection.append(rows[offset])
                if len(selection) == args.episode_count:
                    break
        if len(selection) == args.episode_count:
            break
    if len(selection) != args.episode_count:
        raise RuntimeError(
            f"only {len(selection)} reachable episodes under the per-scene cap"
        )
    selected_scenes = {row["scene_key"] for row in selection}
    output = {
        "schema": "nav3r-vlnce-r2r-selection/v1-heldout-model",
        "dataset": "official VLN-CE R2R",
        "split": args.split,
        "seed": int(args.seed),
        "episode_count": len(selection),
        "unique_scene_count": len(selected_scenes),
        "maximum_episodes_per_scene": int(args.maximum_episodes_per_scene),
        "official_success_distance_m": 3.0,
        "official_max_episode_steps": 500,
        "official_rgb_sensor": {"width": 224, "height": 224, "hfov": 90},
        "official_depth_sensor": {"width": 256, "height": 256, "hfov": 90},
        "official_turn_degrees": 15.0,
        "official_forward_step_m": 0.25,
        "official_allow_sliding": True,
        "uses_goal_coordinates_for_policy": False,
        "goal_and_reference_path_used_only_for_selection_audit_and_evaluation": True,
        "excluded_selection_sha256": sorted(exclusion_hashes),
        "episodes": selection,
    }
    output["selection_sha256"] = canonical_sha(output)
    write_json(args.output, output)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    random.seed(0)
    main()
