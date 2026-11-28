#!/usr/bin/env python3
"""Plan label-free overlapping zplusm windows over a full camera trajectory."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def group_consecutive_positions(
    poses: np.ndarray, *, tolerance_m: float
) -> list[list[int]]:
    centers = np.asarray(poses, dtype=np.float64)[:, :3, 3]
    groups: list[list[int]] = []
    for index, center in enumerate(centers):
        if not groups:
            groups.append([index])
            continue
        group_center = centers[groups[-1]].mean(axis=0)
        if np.linalg.norm(center - group_center) <= tolerance_m:
            groups[-1].append(index)
        else:
            groups.append([index])
    return groups


def choose_path_facing_frames(
    groups: list[list[int]], poses: np.ndarray
) -> list[int]:
    centers = np.asarray(poses, dtype=np.float64)[:, :3, 3]
    group_centers = np.stack([centers[group].mean(axis=0) for group in groups])
    chosen = []
    for local_index, group in enumerate(groups):
        if len(groups) == 1:
            chosen.append(group[0])
            continue
        if local_index + 1 < len(groups):
            direction = group_centers[local_index + 1] - group_centers[local_index]
        else:
            direction = group_centers[local_index] - group_centers[local_index - 1]
        direction /= max(float(np.linalg.norm(direction)), 1.0e-12)
        alignments = []
        for frame_index in group:
            forward = -np.asarray(poses[frame_index], dtype=np.float64)[:3, 2]
            forward /= max(float(np.linalg.norm(forward)), 1.0e-12)
            alignments.append(float(np.dot(forward, direction)))
        chosen.append(group[int(np.argmax(alignments))])
    return chosen


def plan_windows(
    poses: np.ndarray,
    *,
    window_size: int = 8,
    stride: int = 7,
    same_position_tolerance_m: float = 0.01,
    max_step_m: float = 0.75,
) -> tuple[list[list[int]], dict[str, object]]:
    if window_size < 2 or stride < 1 or stride >= window_size:
        raise ValueError("Require window_size>=2 and 1<=stride<window_size")
    groups = group_consecutive_positions(
        poses, tolerance_m=same_position_tolerance_m
    )
    centers = np.asarray(poses, dtype=np.float64)[:, :3, 3]
    group_centers = np.stack([centers[group].mean(axis=0) for group in groups])
    steps = np.linalg.norm(np.diff(group_centers, axis=0), axis=1)
    segments: list[tuple[int, int]] = []
    start = 0
    for index, step in enumerate(steps):
        if step > max_step_m:
            segments.append((start, index + 1))
            start = index + 1
    segments.append((start, len(groups)))

    windows: list[list[int]] = []
    segment_metadata = []
    for segment_start, segment_stop in segments:
        segment_groups = groups[segment_start:segment_stop]
        # Camera-only Sim(3) needs at least three non-collinear
        # correspondences. Two-position fragments cannot be calibrated by the
        # production bridge and must use the already verified base fallback.
        if len(segment_groups) < 3:
            continue
        starts = list(range(0, max(1, len(segment_groups) - window_size + 1), stride))
        last_start = max(0, len(segment_groups) - window_size)
        if not starts or starts[-1] != last_start:
            starts.append(last_start)
        segment_windows = []
        for local_start in sorted(set(starts)):
            block = segment_groups[local_start : local_start + window_size]
            frame_indices = choose_path_facing_frames(block, poses)
            if len(frame_indices) < 3:
                continue
            windows.append(frame_indices)
            block_centers = np.stack([centers[group].mean(axis=0) for group in block])
            segment_windows.append(
                {
                    "group_start": segment_start + local_start,
                    "group_stop": segment_start + local_start + len(block),
                    "frame_indices": frame_indices,
                    "path_length_m": float(
                        np.linalg.norm(np.diff(block_centers, axis=0), axis=1).sum()
                    ),
                }
            )
        segment_metadata.append(
            {
                "group_start": segment_start,
                "group_stop": segment_stop,
                "distinct_position_count": len(segment_groups),
                "windows": segment_windows,
            }
        )
    if not windows:
        raise RuntimeError("No multi-view geometry window could be planned")
    metadata = {
        "distinct_position_count": len(groups),
        "maximum_consecutive_step_m": float(steps.max(initial=0.0)),
        "same_position_tolerance_m": same_position_tolerance_m,
        "max_step_gate_m": max_step_m,
        "window_size": window_size,
        "stride": stride,
        "segments": segment_metadata,
        "uses_navigation_labels_or_metrics": False,
    }
    return windows, metadata


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--stride", type=int, default=7)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    frames = sorted((args.scene_root / "color").glob("*.png"))
    frames += sorted((args.scene_root / "color").glob("*.jpg"))
    if not frames:
        raise FileNotFoundError("No RGB frames")
    poses = []
    for frame in frames:
        with np.load(args.scene_root / "cam" / f"{frame.stem}.npz") as camera:
            poses.append(np.asarray(camera["pose"], dtype=np.float64))
    windows, metadata = plan_windows(
        np.stack(poses), window_size=args.window_size, stride=args.stride
    )
    payload = {
        "schema": "nav3r-zplusm-geometry-window-plan/v1",
        "status": "ready",
        "scene_id": args.scene_root.name.removeprefix("hm3d-"),
        "scene_root": str(args.scene_root.resolve()),
        "frame_count": len(frames),
        "window_count": len(windows),
        "windows": [
            {
                "window_index": index,
                "frame_indices": frame_indices,
                "frame_names": [frames[item].name for item in frame_indices],
            }
            for index, frame_indices in enumerate(windows)
        ],
        "planning": metadata,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload))


if __name__ == "__main__":
    main()
