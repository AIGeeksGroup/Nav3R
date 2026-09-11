#!/usr/bin/env python3
"""Audit cross-decision semantic binding in causal ZPlusM/PTv3 caches.

Candidate-local points are mapped from their synchronized reference-agent
frame back to Habitat world coordinates.  The audit compares the frozen RGB
segment feature attached to the same metric voxel across later decisions with
a deterministic wrong voxel from that same later decision.  It uses neither
navigation labels nor goal coordinates.

This measures cumulative-memory binding consistency, not an independent raw
image recognition score or a navigation metric.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch


CONTROL_SEED = 2026081701
BOOTSTRAP_SAMPLES = 5000


def read_labels(
    path: Path | Sequence[Path], *, task: str = "objectnav"
) -> list[dict[str, Any]]:
    paths = [path] if isinstance(path, Path) else list(path)
    if not paths:
        raise RuntimeError("semantic-binding audit received no label files")
    rows = []
    for current in paths:
        with current.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    rows.append(json.loads(line))
    if not rows:
        raise RuntimeError("semantic-binding audit received no labels")
    expected_schema = (
        "nav3r-objectnav-training-teacher/v26"
        if task == "objectnav"
        else "nav3r-vlnce-training-teacher/v30"
    )
    if {row.get("schema") for row in rows} != {expected_schema}:
        raise RuntimeError("semantic-binding label schema/task mismatch")
    if {row.get("split") for row in rows} != {"train"}:
        raise RuntimeError("semantic-binding audit accepts official train only")
    return rows


def agent_points_to_world(points: np.ndarray, pose_c2w: np.ndarray) -> np.ndarray:
    """Invert x-right/y-forward/z-up to Habitat OpenGL camera and world."""

    points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    pose = np.asarray(pose_c2w, dtype=np.float32)
    if pose.shape != (4, 4):
        raise ValueError("point reference pose must be 4x4")
    camera_gl = np.stack(
        (points[:, 0], points[:, 2], -points[:, 1]), axis=-1
    )
    return camera_gl @ pose[:3, :3].T + pose[:3, 3]


def stable_voxel_order(keys: np.ndarray, identity: str) -> np.ndarray:
    salt = int.from_bytes(
        hashlib.sha256(identity.encode("utf-8")).digest()[:8], "little"
    )
    values = (
        keys[:, 0].astype(np.int64) * 73856093
        ^ keys[:, 1].astype(np.int64) * 19349663
        ^ keys[:, 2].astype(np.int64) * 83492791
        ^ np.int64(salt & ((1 << 63) - 1))
    )
    return np.argsort(values, kind="stable")


def cache_semantic_voxels(
    path: Path,
    *,
    voxel_size_m: float,
    maximum_voxels: int,
) -> dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema") != "nav3r-online-candidate-local-decision-cache/v26":
        raise RuntimeError(f"unsupported cache schema: {path}")
    if payload.get("goal_coordinates_in_artifact") is not False:
        raise RuntimeError(f"goal coordinates leaked into cache: {path}")
    local = payload["local_memory"]
    mask = (
        local["local_point_mask"][0].bool()
        & local["local_semantic_mask"][0].bool()
    )
    points = local["local_point_locs"][0][mask].float().numpy()
    features = local["local_semantic_features"][0][mask].float().numpy()
    if not len(points):
        return {}
    world = agent_points_to_world(
        points, np.asarray(payload["point_reference_pose_c2w_opengl"])
    )
    norms = np.linalg.norm(features, axis=-1)
    finite = (
        np.isfinite(world).all(axis=-1)
        & np.isfinite(features).all(axis=-1)
        & (norms > 1.0e-8)
    )
    world = world[finite]
    features = features[finite]
    norms = norms[finite]
    if not len(world):
        return {}
    features = features / norms[:, None]
    keys = np.rint(world / float(voxel_size_m)).astype(np.int64)
    _, unique_indices = np.unique(keys, axis=0, return_index=True)
    keys = keys[unique_indices]
    world = world[unique_indices]
    features = features[unique_indices]
    order = stable_voxel_order(keys, str(path))[: int(maximum_voxels)]
    return {
        tuple(int(value) for value in keys[index]): (
            world[index],
            features[index],
        )
        for index in order.tolist()
    }


def wrong_key(
    key: tuple[int, int, int],
    first_world: np.ndarray,
    current: Mapping[tuple[int, int, int], tuple[np.ndarray, np.ndarray]],
    *,
    minimum_distance_m: float,
) -> tuple[int, int, int] | None:
    candidates = sorted(current)
    if len(candidates) < 2:
        return None
    mixed = (
        key[0] * 73856093
        ^ key[1] * 19349663
        ^ key[2] * 83492791
        ^ CONTROL_SEED
    )
    start = abs(int(mixed)) % len(candidates)
    for offset in range(len(candidates)):
        candidate = candidates[(start + offset) % len(candidates)]
        if candidate == key:
            continue
        candidate_world = current[candidate][0]
        if float(np.linalg.norm(candidate_world - first_world)) >= minimum_distance_m:
            return candidate
    return None


def bootstrap_scene_mean(values: Mapping[str, list[float]]) -> dict[str, float]:
    scene_means = np.asarray(
        [np.mean(values[scene]) for scene in sorted(values)], dtype=np.float64
    )
    if not len(scene_means):
        return {"low": float("nan"), "high": float("nan")}
    generator = np.random.default_rng(CONTROL_SEED)
    indices = generator.integers(
        0, len(scene_means), size=(BOOTSTRAP_SAMPLES, len(scene_means))
    )
    samples = scene_means[indices].mean(axis=1)
    low, high = np.percentile(samples, [2.5, 97.5])
    return {"low": float(low), "high": float(high)}


def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


def audit(
    rows: list[dict[str, Any]],
    *,
    voxel_size_m: float,
    minimum_wrong_distance_m: float,
    maximum_pairs_per_transition: int,
    maximum_voxels_per_cache: int,
    minimum_pair_count: int,
    minimum_scene_count: int,
    minimum_same_median: float,
    minimum_median_gain: float,
    task: str = "objectnav",
) -> dict[str, Any]:
    by_episode: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_episode.setdefault(str(row["episode_identity_sha256"]), []).append(row)
    same_values: list[float] = []
    wrong_values: list[float] = []
    scene_deltas: dict[str, list[float]] = {}
    transition_count = 0
    eligible_transition_count = 0
    cache_count = 0
    for episode in sorted(by_episode):
        episode_rows = sorted(
            by_episode[episode], key=lambda row: int(row["decision_index"])
        )
        previous = None
        for row in episode_rows:
            current = cache_semantic_voxels(
                Path(row["training_cache_path"]),
                voxel_size_m=voxel_size_m,
                maximum_voxels=maximum_voxels_per_cache,
            )
            cache_count += 1
            if previous is not None:
                transition_count += 1
                common = np.asarray(
                    sorted(set(previous) & set(current)), dtype=np.int64
                )
                if len(common):
                    order = stable_voxel_order(
                        common,
                        f"{episode}:{int(row['decision_index'])}",
                    )[: int(maximum_pairs_per_transition)]
                    transition_deltas = []
                    for index in order.tolist():
                        key = tuple(int(value) for value in common[index])
                        previous_world, previous_feature = previous[key]
                        other = wrong_key(
                            key,
                            previous_world,
                            current,
                            minimum_distance_m=minimum_wrong_distance_m,
                        )
                        if other is None:
                            continue
                        same = float(np.dot(previous_feature, current[key][1]))
                        wrong = float(np.dot(previous_feature, current[other][1]))
                        same_values.append(same)
                        wrong_values.append(wrong)
                        transition_deltas.append(same - wrong)
                    if transition_deltas:
                        eligible_transition_count += 1
                        scene_deltas.setdefault(str(row["scene_id"]), []).append(
                            float(np.mean(transition_deltas))
                        )
            previous = current

    same_array = np.asarray(same_values, dtype=np.float64)
    wrong_array = np.asarray(wrong_values, dtype=np.float64)
    same_median = float(np.median(same_array)) if len(same_array) else float("nan")
    wrong_median = float(np.median(wrong_array)) if len(wrong_array) else float("nan")
    median_gain = same_median - wrong_median
    interval = bootstrap_scene_mean(scene_deltas)
    same_mean = float(np.mean(same_array)) if len(same_array) else float("nan")
    wrong_mean = float(np.mean(wrong_array)) if len(wrong_array) else float("nan")
    delta_mean = (
        float(np.mean(same_array - wrong_array))
        if len(same_array)
        else float("nan")
    )
    gates = {
        "official_train_split_only": True,
        "goal_coordinates_absent_from_every_cache": True,
        "minimum_paired_voxel_count": len(same_values) >= int(minimum_pair_count),
        "minimum_scene_count": len(scene_deltas) >= int(minimum_scene_count),
        "same_voxel_median_cosine_at_least_threshold": bool(
            np.isfinite(same_median) and same_median >= float(minimum_same_median)
        ),
        "same_minus_wrong_median_at_least_threshold": bool(
            np.isfinite(median_gain) and median_gain >= float(minimum_median_gain)
        ),
        "scene_bootstrap_mean_gain_ci95_low_above_zero": bool(
            np.isfinite(interval["low"]) and interval["low"] > 0.0
        ),
    }
    return {
        "schema": "nav3r-online-semantic-binding-audit/v51",
        "task": task,
        "status": "pass" if all(gates.values()) else "fail",
        "interpretation": (
            "cumulative cross-decision point-to-frozen-RGB-segment binding "
            "consistency; not a navigation metric"
        ),
        "cache_count": cache_count,
        "episode_count": len(by_episode),
        "transition_count": transition_count,
        "eligible_transition_count": eligible_transition_count,
        "scene_count": len(scene_deltas),
        "paired_voxel_count": len(same_values),
        "same_voxel_cosine": {
            "mean": finite_or_none(same_mean),
            "median": finite_or_none(same_median),
        },
        "wrong_voxel_cosine": {
            "mean": finite_or_none(wrong_mean),
            "median": finite_or_none(wrong_median),
        },
        "same_minus_wrong": {
            "mean": finite_or_none(delta_mean),
            "median_difference": finite_or_none(median_gain),
            "scene_cluster_bootstrap_mean_ci95": {
                key: finite_or_none(value) for key, value in interval.items()
            },
        },
        "predeclared_thresholds": {
            "voxel_size_m": voxel_size_m,
            "minimum_wrong_distance_m": minimum_wrong_distance_m,
            "maximum_pairs_per_transition": maximum_pairs_per_transition,
            "maximum_voxels_per_cache": maximum_voxels_per_cache,
            "minimum_pair_count": minimum_pair_count,
            "minimum_scene_count": minimum_scene_count,
            "minimum_same_median_cosine": minimum_same_median,
            "minimum_same_minus_wrong_median": minimum_median_gain,
            "bootstrap_samples": BOOTSTRAP_SAMPLES,
        },
        "gates": gates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--task", choices=("objectnav", "vlnce"), default="objectnav")
    parser.add_argument("--voxel-size-m", type=float, default=0.05)
    parser.add_argument("--minimum-wrong-distance-m", type=float, default=0.50)
    parser.add_argument("--maximum-pairs-per-transition", type=int, default=256)
    parser.add_argument("--maximum-voxels-per-cache", type=int, default=2048)
    parser.add_argument("--minimum-pair-count", type=int, default=1000)
    parser.add_argument("--minimum-scene-count", type=int, default=30)
    parser.add_argument("--minimum-same-median", type=float, default=0.50)
    parser.add_argument("--minimum-median-gain", type=float, default=0.05)
    args = parser.parse_args()
    if min(
        args.voxel_size_m,
        args.minimum_wrong_distance_m,
        args.maximum_pairs_per_transition,
        args.maximum_voxels_per_cache,
        args.minimum_pair_count,
        args.minimum_scene_count,
    ) <= 0:
        raise ValueError("semantic-binding thresholds must be positive")
    result = audit(
        read_labels(args.label, task=args.task),
        voxel_size_m=args.voxel_size_m,
        minimum_wrong_distance_m=args.minimum_wrong_distance_m,
        maximum_pairs_per_transition=args.maximum_pairs_per_transition,
        maximum_voxels_per_cache=args.maximum_voxels_per_cache,
        minimum_pair_count=args.minimum_pair_count,
        minimum_scene_count=args.minimum_scene_count,
        minimum_same_median=args.minimum_same_median,
        minimum_median_gain=args.minimum_median_gain,
        task=args.task,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    if result["status"] != "pass":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
