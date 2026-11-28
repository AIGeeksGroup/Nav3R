#!/usr/bin/env python3
"""Re-label cached ObjectNav decisions with MTU3D-style multi-positive targets.

This is an offline teacher pass.  It reads the already frozen pre-decision
candidate locations and official train episode goal viewpoints, computes
labels after the fact, and never changes the recorded rollout or cache.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

import habitat_sim
import numpy as np

from nav3r.navigation.mtu3d_objectnav import (
    select_objectnav_teacher_candidate,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--labels", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--records-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--scene-shard-count", type=int, default=1)
    parser.add_argument("--scene-shard-index", type=int, default=0)
    parser.add_argument("--object-positive-distance-m", type=float, default=1.0)
    parser.add_argument("--maximum-candidate-snap-m", type=float, default=1.0)
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def load_gzip_json(path: Path) -> Any:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def load_navigation_records(root: Path) -> dict[str, dict[str, Any]]:
    paths = sorted(root.glob("shard*/records_mtu3d_baseline_*.jsonl"))
    if not paths:
        raise FileNotFoundError("no frozen MTU3D navigation records found")
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        for row in load_jsonl(path):
            identity = str(row["identity_sha256"])
            if identity in records:
                raise RuntimeError(f"duplicate navigation episode: {identity}")
            if row.get("policy") != "mtu3d_baseline" or row.get("status") != "complete":
                raise RuntimeError("multi-positive relabeling requires complete baseline rollouts")
            records[identity] = row
    return records


def official_goal_positions(
    content: Mapping[str, Any], episode: Mapping[str, Any]
) -> list[list[float]]:
    raw_goals = episode.get("goals")
    if not raw_goals:
        by_category = content.get("goals_by_category", {})
        key = episode.get("goals_key")
        if key in by_category:
            raw_goals = by_category[key]
        else:
            category = str(episode["object_category"])
            matches = [
                value
                for goal_key, value in by_category.items()
                if goal_key == category or goal_key.endswith("_" + category)
            ]
            if len(matches) != 1:
                raise RuntimeError(f"cannot resolve official goals for {category}")
            raw_goals = matches[0]
    positions = []
    for goal in raw_goals or []:
        viewpoints = goal.get("view_points", [])
        for viewpoint in viewpoints:
            state = viewpoint.get("agent_state", viewpoint)
            if "position" in state:
                positions.append([float(value) for value in state["position"]])
        if not viewpoints and "position" in goal:
            positions.append([float(value) for value in goal["position"]])
    if not positions:
        raise RuntimeError("official episode has no goal viewpoints")
    return positions


def scene_navmesh(scene_root: Path, scene_id: str) -> Path:
    matches = sorted(
        scene_root.glob(f"*/*-{scene_id}/{scene_id}.basis.navmesh")
    )
    if len(matches) != 1:
        raise RuntimeError(
            f"expected one HM3D navmesh for {scene_id}, found {len(matches)}"
        )
    return matches[0].resolve()


def geodesic_distance(
    pathfinder: habitat_sim.PathFinder,
    start: np.ndarray,
    goals: np.ndarray,
) -> float:
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_ends = np.asarray(goals, dtype=np.float32)
    return float(path.geodesic_distance) if pathfinder.find_path(path) else math.inf


def candidate_goal_geodesics(
    pathfinder: habitat_sim.PathFinder,
    candidates: np.ndarray,
    goals: np.ndarray,
    real_mask: Iterable[bool],
    *,
    object_positive_distance_m: float,
    maximum_candidate_snap_m: float,
) -> list[float]:
    candidates = np.asarray(candidates, dtype=np.float32).reshape(-1, 3)
    goals = np.asarray(goals, dtype=np.float32).reshape(-1, 3)
    real = np.asarray(list(real_mask), dtype=bool)
    if len(real) != len(candidates):
        raise ValueError("candidate locations and class mask do not align")
    real_near_goal = np.zeros(len(candidates), dtype=bool)
    real_indices = np.flatnonzero(real)
    for start in range(0, len(goals), 2048):
        goal_chunk = goals[start : start + 2048]
        if len(real_indices):
            distances = np.linalg.norm(
                candidates[real_indices, None, :] - goal_chunk[None, :, :],
                axis=-1,
            )
            real_near_goal[real_indices] |= (
                distances.min(axis=1) <= object_positive_distance_m
            )
    needs_geodesic = (~real) | real_near_goal
    values = [math.inf] * len(candidates)
    for index in np.flatnonzero(needs_geodesic).tolist():
        candidate = candidates[index]
        snapped = np.asarray(pathfinder.snap_point(candidate), dtype=np.float32)
        snap_distance = float(np.linalg.norm(snapped - candidate))
        if (
            not np.isfinite(snapped).all()
            or not math.isfinite(snap_distance)
            or snap_distance > maximum_candidate_snap_m
        ):
            continue
        values[index] = geodesic_distance(pathfinder, snapped, goals)
    return values


def main() -> None:
    args = parse_args()
    if (
        args.scene_shard_count < 1
        or not 0 <= args.scene_shard_index < args.scene_shard_count
    ):
        raise ValueError("invalid scene shard")
    if min(args.object_positive_distance_m, args.maximum_candidate_snap_m) <= 0:
        raise ValueError("teacher distances must be positive")

    labels = load_jsonl(args.labels.resolve())
    selection = load_json(args.selection.resolve())
    episodes = {
        str(row["identity_sha256"]): row for row in selection["episodes"]
    }
    records = load_navigation_records(args.records_root.resolve())
    scenes = sorted({str(row["scene_id"]) for row in labels})
    assigned = {
        scene
        for offset, scene in enumerate(scenes)
        if offset % args.scene_shard_count == args.scene_shard_index
    }
    labels = [row for row in labels if str(row["scene_id"]) in assigned]

    content_cache: dict[Path, dict[str, Any]] = {}
    pathfinder: habitat_sim.PathFinder | None = None
    current_scene: str | None = None
    output_rows = []
    legacy_exact = 0
    for row in labels:
        identity = str(row["episode_identity_sha256"])
        episode_meta = episodes[identity]
        record = records[identity]
        scene = str(row["scene_id"])
        if scene != str(episode_meta["scene_id"]) or scene != str(record["scene_id"]):
            raise RuntimeError("scene identity drift across label/selection/record")
        if current_scene != scene:
            pathfinder = habitat_sim.PathFinder()
            if not pathfinder.load_nav_mesh(str(scene_navmesh(args.scene_root, scene))):
                raise RuntimeError(f"failed to load navmesh for {scene}")
            current_scene = scene
        assert pathfinder is not None

        content_path = Path(episode_meta["content_path"])
        content = content_cache.setdefault(content_path, load_gzip_json(content_path))
        episode = content["episodes"][int(episode_meta["episode_index"])]
        if str(episode.get("episode_id")) != str(episode_meta["episode_id"]):
            raise RuntimeError("official episode index/id mismatch")
        goals = np.asarray(official_goal_positions(content, episode), dtype=np.float32)

        decision_index = int(row["decision_index"])
        trace = record["decision_trace"]
        if not 0 <= decision_index < len(trace):
            raise RuntimeError("decision index is outside navigation trace")
        decision = trace[decision_index]
        legacy = decision.get("causal_training_teacher")
        if legacy is None or int(legacy["target_candidate_index"]) != int(
            row["target_candidate_index"]
        ):
            raise RuntimeError("legacy label and decision trace teacher drifted")
        details = decision["details"]
        candidates = details.get("candidate_locs_habitat_world_xyz")
        real = details["candidate_real_object_mask"]
        if candidates is None or len(candidates) != int(row["candidate_count"]):
            raise RuntimeError("decision trace lacks synchronized world candidates")
        distances = candidate_goal_geodesics(
            pathfinder,
            np.asarray(candidates, dtype=np.float32),
            goals,
            real,
            object_positive_distance_m=args.object_positive_distance_m,
            maximum_candidate_snap_m=args.maximum_candidate_snap_m,
        )
        teacher = select_objectnav_teacher_candidate(
            candidate_real_object_mask=real,
            candidate_goal_geodesic_m=distances,
            object_positive_distance_m=args.object_positive_distance_m,
        )
        if teacher is None:
            raise RuntimeError("previously valid teacher became unavailable")
        if int(teacher["target_candidate_index"]) != int(row["target_candidate_index"]):
            raise RuntimeError("offline relabel does not reproduce legacy nearest target")
        legacy_exact += 1
        updated = dict(row)
        updated.update(teacher)
        updated["schema"] = "nav3r-objectnav-training-teacher/v86"
        updated["teacher_label_format"] = "mtu3d_multi_positive_binary_mask"
        updated["official_mtu3d_online_selection_order"] = (
            "decision_class_then_ground_argmax_within_class"
        )
        updated["relabel_uses_only_official_train_teacher_after_policy_decision"] = True
        output_rows.append(updated)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in output_rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    object_rows = [row for row in output_rows if int(row["decision_label"]) == 1]
    report = {
        "schema": "nav3r-objectnav-multi-positive-relabel/v86",
        "status": "pass",
        "scene_shard_count": args.scene_shard_count,
        "scene_shard_index": args.scene_shard_index,
        "scene_count": len(assigned),
        "row_count": len(output_rows),
        "object_row_count": len(object_rows),
        "frontier_row_count": len(output_rows) - len(object_rows),
        "object_positive_count_mean": (
            float(np.mean([row["target_positive_count"] for row in object_rows]))
            if object_rows
            else None
        ),
        "object_rows_with_multiple_positives": sum(
            int(row["target_positive_count"] > 1) for row in object_rows
        ),
        "legacy_nearest_target_exact_count": legacy_exact,
        "goal_coordinates_written_to_label": False,
        "goal_coordinates_written_to_cache": False,
        "rollout_changed": False,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
