#!/usr/bin/env python3
"""Materialize resume-safe RGB-D/pose/action trajectories for the FIS cache.

Run only on the R2R ``train`` split for training data. ``val_seen`` and
``val_unseen`` may be rendered for evaluation, but this script records their
allowed uses from the immutable cache index and never changes split ownership.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np


def load_index(path: Path) -> dict[tuple[str, str, str], dict[str, Any]]:
    records: dict[tuple[str, str, str], dict[str, Any]] = {}
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            key = (str(record["episode_id"]), str(record["trajectory_id"]), Path(record["scene_id"]).stem)
            if key in records:
                raise RuntimeError(f"duplicate cache key: {key}")
            records[key] = record
    return records


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def quaternion_list(rotation: Any) -> list[float]:
    return [float(rotation.x), float(rotation.y), float(rotation.z), float(rotation.w)]


def current_key(episode: Any) -> tuple[str, str, str]:
    trajectory = getattr(episode, "trajectory_id", None)
    instruction = getattr(episode, "instruction", None)
    if trajectory is None and instruction is not None:
        trajectory = getattr(instruction, "trajectory_id", "")
    return str(episode.episode_id), str(trajectory), Path(str(episode.scene_id)).stem


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctnav-root", type=Path, required=True)
    parser.add_argument("--habitat-config", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val_seen", "val_unseen"), required=True)
    parser.add_argument("--gpu-device-id", type=int, required=True)
    parser.add_argument("--sensor-size", type=int, default=384)
    parser.add_argument("--rgb-hfov", type=float, default=120.0)
    parser.add_argument("--success-distance", type=float, default=1.0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--result-json", type=Path)
    args = parser.parse_args()

    if args.num_shards < 1:
        raise ValueError("num-shards must be positive")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("shard-index must be in [0, num-shards)")

    sys.path.insert(0, str(args.correctnav_root.resolve()))
    import habitat
    from habitat.config.read_write import read_write
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower
    from config_utils import r2r_w_config

    index = load_index(args.index_jsonl)
    selected = {key: value for key, value in index.items() if value["split"] == args.split}
    if len(selected) != len(index):
        raise RuntimeError("index-jsonl contains records from another split")
    scenes = sorted({Path(str(value["scene_id"])).stem for value in selected.values()})
    shard_scenes = {
        scene for scene_index, scene in enumerate(scenes)
        if scene_index % args.num_shards == args.shard_index
    }
    selected = {
        key: value
        for key, value in selected.items()
        if Path(str(value["scene_id"])).stem in shard_scenes
    }
    if not selected:
        raise RuntimeError(
            f"shard {args.shard_index}/{args.num_shards} selected no indexed episodes"
        )

    config = r2r_w_config(path=str(args.habitat_config.resolve()), stage=args.split, img_size=args.sensor_size)
    with read_write(config):
        config.habitat.dataset.split = args.split
        config.habitat.dataset.scenes_dir = str(args.data_root / "scenes")
        config.habitat.dataset.data_path = str(args.data_root / "datasets/vlnnav/r2r" / args.split / f"{args.split}.json.gz")
        config.habitat.simulator.scene_dataset = str(args.data_root / "scenes/mp3d/mp3d.scene_dataset_config.json")
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = int(args.gpu_device_id)
        agent = config.habitat.simulator.agents.main_agent
        agent.sim_sensors.rgb_sensor.width = args.sensor_size
        agent.sim_sensors.rgb_sensor.height = args.sensor_size
        agent.sim_sensors.rgb_sensor.hfov = int(round(args.rgb_hfov))
        agent.sim_sensors.depth_sensor.width = args.sensor_size
        agent.sim_sensors.depth_sensor.height = args.sensor_size
        agent.sim_sensors.depth_sensor.hfov = int(round(args.rgb_hfov))
        agent.sim_sensors.depth_sensor.normalize_depth = False
        agent.sim_sensors.depth_sensor.max_depth = 5.0

    environment = habitat.Env(config=config)
    matched_episodes = [
        episode for episode in environment.episodes if current_key(episode) in selected
    ]
    if len(matched_episodes) != len(selected):
        matched_keys = {current_key(episode) for episode in matched_episodes}
        missing_keys = sorted(set(selected).difference(matched_keys))
        environment.close()
        raise RuntimeError(
            f"Habitat exposed only {len(matched_episodes)}/{len(selected)} shard episodes; "
            f"first missing keys: {missing_keys[:3]}"
        )
    environment.episodes = matched_episodes
    follower = ShortestPathFollower(environment.sim, args.success_distance, False)
    episode_limit = len(selected) if args.max_episodes <= 0 else min(args.max_episodes, len(selected))
    complete = skipped = 0
    episodes: list[dict[str, Any]] = []
    try:
        for _ in range(len(environment.episodes)):
            observation = environment.reset()
            key = current_key(environment.current_episode)
            record = selected.get(key)
            if record is None:
                continue
            episode_root = Path(record["cache_paths"]["episode_root"])
            manifest_path = episode_root / "trajectory.json"
            if manifest_path.is_file():
                existing = json.loads(manifest_path.read_text(encoding="utf-8"))
                if existing.get("status") == "complete" and existing.get("sample_identity_sha256") == record["sample_identity_sha256"]:
                    skipped += 1
                    episodes.append(
                        {
                            "episode_id": record["episode_id"],
                            "trajectory_id": record["trajectory_id"],
                            "scene_id": record["scene_id"],
                            "sample_identity_sha256": record["sample_identity_sha256"],
                            "episode_root": str(episode_root),
                            "trajectory_manifest": str(manifest_path),
                            "state": "already_complete",
                            "frame_count": int(existing.get("frame_count", 0)),
                        }
                    )
                    if complete + skipped >= episode_limit:
                        break
                    continue
            rgb_root = episode_root / "rgb"
            depth_root = episode_root / "depth"
            rgb_root.mkdir(parents=True, exist_ok=True)
            depth_root.mkdir(parents=True, exist_ok=True)
            poses: list[dict[str, Any]] = []
            actions: list[int] = []
            step_index = 0
            for reference_position in environment.current_episode.reference_path[1:]:
                while True:
                    action = follower.get_next_action(reference_position)
                    if action == 0:
                        break
                    state = environment.sim.get_agent_state()
                    sensor_state = state.sensor_states.get("rgb", state)
                    rgb = np.asarray(observation["rgb"], dtype=np.uint8)
                    depth = np.asarray(observation["depth"], dtype=np.float32).squeeze()
                    cv2.imwrite(str(rgb_root / f"{step_index:05d}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    np.savez_compressed(depth_root / f"{step_index:05d}.npz", depth_m=depth)
                    poses.append(
                        {
                            "step": step_index,
                            "timestamp_s": float(step_index),
                            "position": [float(value) for value in sensor_state.position],
                            "rotation_xyzw": quaternion_list(sensor_state.rotation),
                            "action": int(action),
                        }
                    )
                    actions.append(int(action))
                    observation = environment.step(int(action))
                    step_index += 1
            actions.append(0)
            with (episode_root / "poses.jsonl").open("w", encoding="utf-8") as handle:
                for pose in poses:
                    handle.write(json.dumps(pose, sort_keys=True) + "\n")
            atomic_json(
                manifest_path,
                {
                    "schema": "nav3r-r2r-fis-rgbd-trajectory/v1",
                    "status": "complete",
                    "sample_identity_sha256": record["sample_identity_sha256"],
                    "split": args.split,
                    "allowed_uses": record["allowed_uses"],
                    "episode_id": record["episode_id"],
                    "trajectory_id": record["trajectory_id"],
                    "scene_id": record["scene_id"],
                    "instruction": record["instruction"],
                    "actions": actions,
                    "frame_count": len(poses),
                    "sensor": {
                        "size": args.sensor_size,
                        "rgb_hfov": args.rgb_hfov,
                        "depth_unit": "metre",
                        "depth_max_m": 5.0,
                    },
                },
            )
            complete += 1
            episodes.append(
                {
                    "episode_id": record["episode_id"],
                    "trajectory_id": record["trajectory_id"],
                    "scene_id": record["scene_id"],
                    "sample_identity_sha256": record["sample_identity_sha256"],
                    "episode_root": str(episode_root),
                    "trajectory_manifest": str(manifest_path),
                    "state": "materialized",
                    "frame_count": len(poses),
                }
            )
            print(json.dumps({"complete": complete, "skipped": skipped, "episode": record["episode_id"]}))
            if complete + skipped >= episode_limit:
                break
    finally:
        environment.close()
    if complete + skipped < episode_limit:
        raise RuntimeError(f"only materialized {complete + skipped}/{episode_limit} indexed episodes")
    if args.result_json is not None:
        atomic_json(
            args.result_json,
            {
                "schema": "nav3r-r2r-fis-rgbd-cache-result/v1",
                "status": "complete",
                "split": args.split,
                "index_jsonl": str(args.index_jsonl.resolve()),
                "index_sha256": file_sha256(args.index_jsonl),
                "num_shards": int(args.num_shards),
                "shard_index": int(args.shard_index),
                "shard_scenes": sorted(shard_scenes),
                "requested_episode_count": episode_limit,
                "materialized_episode_count": complete,
                "already_complete_episode_count": skipped,
                "episodes": episodes,
            },
        )


if __name__ == "__main__":
    main()
