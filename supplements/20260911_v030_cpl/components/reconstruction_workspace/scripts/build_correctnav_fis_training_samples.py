#!/usr/bin/env python3
"""Build split-safe lightweight action-step indices from remote FIS caches."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def pose_vector(matrix: Any) -> list[float]:
    pose = np.asarray(matrix, dtype=np.float64)
    quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
    return [*pose[:3, 3].astype(float).tolist(), *quat.astype(float).tolist()]


def goal_auxiliary_targets(
    position: Any,
    rotation_xyzw: Any,
    goal_positions: Any,
    *,
    horizontal_fov_deg: float = 120.0,
    visibility_range_m: float = 5.0,
) -> dict[str, Any]:
    """Build train/val_seen-only goal labels without exposing them as inputs."""
    origin = np.asarray(position, dtype=np.float64)
    goals = np.asarray(goal_positions, dtype=np.float64)
    if origin.shape != (3,) or goals.ndim != 2 or goals.shape[1:] != (3,) or len(goals) < 1:
        raise ValueError("goal auxiliary targets require one pose and at least one 3D goal")
    deltas = goals - origin[None]
    distances = np.linalg.norm(deltas, axis=1)
    selected = int(np.argmin(distances))
    delta = deltas[selected]
    distance = float(distances[selected])
    rotation = Rotation.from_quat(np.asarray(rotation_xyzw, dtype=np.float64)).as_matrix()
    # Habitat/OpenGL sensor c2w: local +x is right and local -z is forward.
    right = rotation[:, 0].copy()
    forward = -rotation[:, 2].copy()
    right[1] = 0.0
    forward[1] = 0.0
    planar = delta.copy()
    planar[1] = 0.0
    right /= max(float(np.linalg.norm(right)), 1.0e-12)
    forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
    planar_norm = float(np.linalg.norm(planar))
    if planar_norm <= 1.0e-12:
        bearing = 0.0
    else:
        direction = planar / planar_norm
        bearing = float(np.arctan2(np.dot(direction, right), np.dot(direction, forward)))
    direction_bin = min(7, int(np.floor(((bearing + np.pi) / (2.0 * np.pi)) * 8.0)))
    distance_bin = int(np.digitize(distance, [1.0, 3.0, 5.0, 10.0], right=False))
    visible_proxy = int(
        abs(bearing) <= np.deg2rad(float(horizontal_fov_deg) / 2.0)
        and distance <= float(visibility_range_m)
    )
    return {
        "goal_visibility_proxy_label": visible_proxy,
        "goal_relative_direction_bin": direction_bin,
        "goal_distance_bin": distance_bin,
        "goal_distance_m": distance,
        "goal_bearing_rad": bearing,
        "goal_index": selected,
        "contract": {
            "visibility": "nearest goal center lies within the horizontal RGB HFOV and the 5m depth sensor range; no occlusion oracle is used",
            "direction_bins": 8,
            "distance_edges_m": [1.0, 3.0, 5.0, 10.0],
            "habitat_camera_convention": "OpenGL c2w; +x right, -z forward",
            "labels_are_supervision_only": True,
        },
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val_seen"), required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--manifest-json", type=Path, required=True)
    parser.add_argument("--history-frames", type=int, default=8)
    parser.add_argument("--prediction-horizon", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=162)
    args = parser.parse_args()
    if args.history_frames < 1 or args.prediction_horizon < 1 or args.max_steps < 1:
        raise ValueError("history/horizon/max-steps must be positive")

    records = load_jsonl(args.index_jsonl)
    temporary = args.output_jsonl.with_suffix(args.output_jsonl.suffix + ".tmp")
    temporary.parent.mkdir(parents=True, exist_ok=True)
    identities: set[str] = set()
    episode_count = sample_count = missing_point_prefix_samples = 0
    with temporary.open("w", encoding="utf-8") as output:
        for record in records:
            if record["split"] != args.split:
                raise RuntimeError("index split mismatch")
            allowed = record["allowed_uses"]
            if args.split == "train" and not allowed["gradient_update"]:
                raise RuntimeError("train sample lacks gradient authorization")
            if args.split == "val_seen" and not allowed["checkpoint_selection"]:
                raise RuntimeError("val_seen sample lacks selection authorization")
            episode_root = Path(record["cache_paths"]["episode_root"])
            trajectory_path = episode_root / "trajectory.json"
            depth_ref_path = episode_root / "features" / "depth_route.json"
            point_ref_path = episode_root / "features" / "point_route.json"
            for required in (trajectory_path, depth_ref_path, point_ref_path):
                if not required.is_file():
                    raise FileNotFoundError(required)
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            depth_ref = json.loads(depth_ref_path.read_text(encoding="utf-8"))
            point_ref = json.loads(point_ref_path.read_text(encoding="utf-8"))
            point_manifest = json.loads(Path(point_ref["shared_manifest"]).read_text(encoding="utf-8"))
            snapshots = point_manifest["snapshots"]
            poses = load_jsonl(episode_root / "poses.jsonl")
            frame_count = int(trajectory["frame_count"])
            actions = [int(value) for value in trajectory["actions"]]
            if len(poses) != frame_count or len(actions) != frame_count + 1 or actions[-1] != 0:
                raise RuntimeError(f"trajectory action/pose contract mismatch: {trajectory_path}")
            for step in range(frame_count):
                available = [snapshot for snapshot in snapshots if int(snapshot["refresh_step"]) <= step]
                latest = available[-1] if available else None
                if latest is None:
                    missing_point_prefix_samples += 1
                start = max(0, step + 1 - args.history_frames)
                action_chunk = actions[step : step + args.prediction_horizon]
                action_chunk.extend([0] * (args.prediction_horizon - len(action_chunk)))
                identity = canonical_sha(
                    {"episode_identity": record["sample_identity_sha256"], "step": step}
                )
                if identity in identities:
                    raise RuntimeError(f"duplicate training sample identity: {identity}")
                identities.add(identity)
                pose = poses[step]
                auxiliary = goal_auxiliary_targets(
                    pose["position"],
                    pose["rotation_xyzw"],
                    record["goal_positions"],
                )
                # Do not normalize by the oracle trajectory length: that value
                # is unknown online and would leak future route duration into
                # every training sample.  The fixed episode step budget is
                # available identically in train and closed-loop inference.
                time_fraction = float(step / args.max_steps)
                sample = {
                    "schema": "nav3r-correctnav-fis-training-sample-ref/v1",
                    "sample_identity": identity,
                    "episode_identity_sha256": record["sample_identity_sha256"],
                    "episode_id": record["episode_id"],
                    "trajectory_id": record["trajectory_id"],
                    "scene_id": record["scene_id"],
                    "split": args.split,
                    "allowed_uses": allowed,
                    "instruction": record["instruction"],
                    "step": step,
                    "frame_count": frame_count,
                    "rgb_paths": [
                        str(episode_root / "rgb" / f"{frame:05d}.jpg")
                        for frame in range(start, step + 1)
                    ],
                    "depth_tokens": depth_ref["shared_depth_tokens"],
                    "depth_frame_index": step,
                    "depth_time": [time_fraction, 0.0, float(np.sin(step)), float(np.cos(step))],
                    "depth_pose": [*pose["position"], *pose["rotation_xyzw"]],
                    "point_available": latest is not None,
                    "point_tokens": latest["ptv3_tokens"] if latest else None,
                    "point_refresh_step": int(latest["refresh_step"]) if latest else None,
                    "point_age": int(step - int(latest["refresh_step"])) if latest else None,
                    "point_time": (
                        [
                            float(int(latest["refresh_step"]) / args.max_steps),
                            float((step - int(latest["refresh_step"])) / 8.0),
                            float(np.sin(int(latest["refresh_step"]))),
                            float(np.cos(int(latest["refresh_step"]))),
                        ]
                        if latest
                        else [0.0, 1.0, 0.0, 1.0]
                    ),
                    "point_pose": pose_vector(latest["reference_camera_pose"]) if latest else [0.0] * 7,
                    "action_labels": action_chunk,
                    "oracle_next_action": int(action_chunk[0]),
                    "goal_visibility_proxy_label": auxiliary[
                        "goal_visibility_proxy_label"
                    ],
                    "goal_relative_direction_bin": auxiliary[
                        "goal_relative_direction_bin"
                    ],
                    "goal_distance_bin": auxiliary["goal_distance_bin"],
                    "goal_auxiliary_contract": auxiliary["contract"],
                    "goal_coordinates_exposed_as_model_input": False,
                    "terminal_stop_is_sequence_tail_only": True,
                    "future_frame_leakage": False,
                }
                output.write(json.dumps(sample, ensure_ascii=False, sort_keys=True) + "\n")
                sample_count += 1
            episode_count += 1
    os.replace(temporary, args.output_jsonl)
    atomic_json(
        args.manifest_json,
        {
            "schema": "nav3r-correctnav-fis-training-sample-index/v1",
            "status": "complete",
            "split": args.split,
            "source_episode_index": str(args.index_jsonl.resolve()),
            "source_episode_index_sha256": file_sha(args.index_jsonl),
            "sample_index": str(args.output_jsonl.resolve()),
            "sample_index_sha256": file_sha(args.output_jsonl),
            "episode_count": episode_count,
            "sample_count": sample_count,
            "unique_sample_identity_count": len(identities),
            "missing_point_prefix_samples": missing_point_prefix_samples,
            "history_frames": args.history_frames,
            "prediction_horizon": args.prediction_horizon,
            "time_normalization_max_steps": args.max_steps,
            "terminal_stop_policy": "stored only as the tail of the last nonterminal action chunk because the accepted RGB-D cache contract has no post-final-action frame",
            "future_frame_leakage": False,
            "goal_auxiliary_supervision": {
                "visibility_proxy_classes": 2,
                "relative_direction_bins": 8,
                "distance_bins": 5,
                "distance_edges_m": [1.0, 3.0, 5.0, 10.0],
                "goal_coordinates_exposed_as_model_input": False,
            },
        },
    )


if __name__ == "__main__":
    main()
