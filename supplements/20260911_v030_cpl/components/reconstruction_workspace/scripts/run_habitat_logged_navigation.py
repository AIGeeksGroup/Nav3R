#!/usr/bin/env python3
"""Execute frozen candidate plans in Habitat-Sim and save metrics/videos."""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import habitat_sim
import imageio.v2 as imageio
import numpy as np
from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
from habitat_sim.utils.common import quat_from_coeffs

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover - video remains valid without labels
    Image = None
    ImageDraw = None


POLICIES = ("baseline", "seed42", "seed123", "seed777", "ensemble")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)


def logged_decision_identity(episode_plan: dict[str, Any]) -> tuple[str, str]:
    """Return the frozen logged-decision identity and a filesystem-safe digest."""
    identity_fields = {
        "scene_id": episode_plan["scene_id"],
        "annotation_episode_id": episode_plan.get("annotation_episode_id"),
        "sub_episode_id": episode_plan.get("sub_episode_id"),
        "time_step": episode_plan.get("time_step"),
        "stable_observation_index": episode_plan.get("stable_observation_index"),
        "object_category": episode_plan.get("object_category"),
    }
    identity = json.dumps(identity_fields, ensure_ascii=False, sort_keys=True)
    digest = hashlib.sha256(identity.encode("utf-8")).hexdigest()
    return identity, digest


def logged_decision_video_stem(episode_plan: dict[str, Any]) -> str:
    """Use the logged decision rather than the reused ObjectNav episode id."""
    _, digest = logged_decision_identity(episode_plan)
    components = (
        episode_plan["scene_id"],
        f"ann-{episode_plan.get('annotation_episode_id', 'na')}",
        f"sub-{episode_plan.get('sub_episode_id', 'na')}",
        f"t-{episode_plan.get('time_step', 'na')}",
        f"obs-{episode_plan.get('stable_observation_index', 'na')}",
        digest[:12],
    )
    return "_".join(safe_name(str(component)) for component in components)


def annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    rgb = np.asarray(frame)[..., :3].astype(np.uint8)
    if Image is None:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    height = 12 + 13 * len(lines)
    draw.rectangle((0, 0, image.width, height), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((5, 4 + 13 * index), line, fill=(255, 255, 255))
    return np.asarray(image)


def load_content(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def episode_goals(content: dict[str, Any], episode: dict[str, Any]) -> list[list[float]]:
    raw_goals = episode.get("goals")
    if not raw_goals:
        by_category = content.get("goals_by_category", {})
        requested_key = episode.get("goals_key")
        if requested_key in by_category:
            raw_goals = by_category[requested_key]
        else:
            category = str(episode.get("object_category", ""))
            matches = [
                value
                for key, value in by_category.items()
                if key == category or key.endswith("_" + category)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Cannot uniquely resolve goals for category={category!r}; "
                    f"matches={len(matches)}"
                )
            raw_goals = matches[0]
    positions: list[list[float]] = []
    for goal in raw_goals or []:
        view_points = goal.get("view_points", [])
        for view_point in view_points:
            state = view_point.get("agent_state", view_point)
            if "position" in state:
                positions.append([float(value) for value in state["position"]])
        if not view_points and "position" in goal:
            positions.append([float(value) for value in goal["position"]])
    if not positions:
        raise RuntimeError("Episode has no goal viewpoints")
    return positions


def geodesic_distance(
    pathfinder: Any, start: np.ndarray, goals: list[list[float]]
) -> float:
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_ends = np.asarray(goals, dtype=np.float32)
    if not pathfinder.find_path(path):
        return float("inf")
    return float(path.geodesic_distance)


def snapped_goals(
    pathfinder: Any, goals: list[list[float]], island: int
) -> list[list[float]]:
    output = []
    for goal in goals:
        snapped = pathfinder.snap_point(
            np.asarray(goal, dtype=np.float32), island_index=island
        )
        if np.isfinite(snapped).all():
            output.append([float(value) for value in snapped])
    if not output:
        raise RuntimeError("No evaluation goal can be snapped to the start island")
    return output


def resolve_logged_goal_start(
    *,
    pathfinder: Any,
    episodes: list[dict[str, Any]],
    episode_plan: dict[str, Any],
    used_episode_indices: set[int],
) -> dict[str, Any]:
    """Resolve a deterministic same-island ObjectNav start without policy use.

    The originally planned start is tried first.  If it cannot reach any logged
    goal point, unused official starts are tried in stable index order, followed
    by already-used starts.  This is a geometry-only compatibility repair.
    """
    planned_index = int(episode_plan["episode_index"])
    if planned_index < 0 or planned_index >= len(episodes):
        raise RuntimeError(f"Planned episode index out of range: {planned_index}")
    planned_episode = episodes[planned_index]
    planned_id = str(planned_episode.get("episode_id", planned_index))
    if planned_id != str(episode_plan["episode_id"]):
        raise RuntimeError("Episode identity changed after planning")

    stable_indices = list(range(len(episodes)))
    candidate_indices = [planned_index]
    candidate_indices.extend(
        index
        for index in stable_indices
        if index != planned_index and index not in used_episode_indices
    )
    candidate_indices.extend(
        index
        for index in stable_indices
        if index != planned_index and index in used_episode_indices
    )
    failures: list[dict[str, Any]] = []
    for candidate_index in candidate_indices:
        candidate = episodes[candidate_index]
        start = np.asarray(candidate["start_position"], dtype=np.float32)
        try:
            island = int(pathfinder.get_island(start))
            goals = snapped_goals(
                pathfinder,
                episode_plan["evaluation_goal_positions_xyz"],
                island,
            )
            distance = geodesic_distance(pathfinder, start, goals)
            if math.isfinite(distance):
                return {
                    "planned_episode_index": planned_index,
                    "planned_episode_id": planned_id,
                    "executed_episode_index": candidate_index,
                    "executed_episode_id": str(
                        candidate.get("episode_id", candidate_index)
                    ),
                    "start_remapped_for_goal_island": candidate_index
                    != planned_index,
                    "start_island_index": island,
                    "initial_geodesic_distance_m": distance,
                    "snapped_goal_count": len(goals),
                }
            failures.append(
                {"episode_index": candidate_index, "reason": "non_finite_geodesic"}
            )
        except Exception as error:
            failures.append(
                {
                    "episode_index": candidate_index,
                    "reason": f"{type(error).__name__}: {error}",
                }
            )
    _, identity_sha = logged_decision_identity(episode_plan)
    raise RuntimeError(
        "No same-scene ObjectNav start can reach logged goal for decision "
        f"{identity_sha}; candidates={len(candidate_indices)}; "
        f"failures={json.dumps(failures, ensure_ascii=False)}"
    )


def preflight_start_goal_mapping(
    *, plan: dict[str, Any], gpu_index: int
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Resolve all 50 geometry pairs before writing any formal video."""
    mappings: dict[str, dict[str, Any]] = {}
    identities: set[str] = set()
    video_stems: set[str] = set()
    scene_audit: list[dict[str, Any]] = []
    for scene_plan in plan["scenes"]:
        if not scene_plan["episodes"]:
            continue
        first = scene_plan["episodes"][0]
        content = load_content(Path(first["objectnav_content_path"]))
        episodes = content["episodes"]
        sim = make_simulator(
            Path(first["scene_path"]), Path(first["navmesh_path"]), gpu_index
        )
        used_indices: set[int] = set()
        resolved_scene: list[dict[str, Any]] = []
        try:
            for episode_plan in scene_plan["episodes"]:
                identity, identity_sha = logged_decision_identity(episode_plan)
                if identity in identities or identity_sha in mappings:
                    raise RuntimeError(f"Duplicate logged decision: {identity}")
                stem = logged_decision_video_stem(episode_plan)
                if stem in video_stems:
                    raise RuntimeError(f"Duplicate video stem: {stem}")
                resolution = resolve_logged_goal_start(
                    pathfinder=sim.pathfinder,
                    episodes=episodes,
                    episode_plan=episode_plan,
                    used_episode_indices=used_indices,
                )
                used_indices.add(int(resolution["executed_episode_index"]))
                resolution.update(
                    {
                        "logged_decision_identity": identity,
                        "logged_decision_identity_sha256": identity_sha,
                        "video_stem": stem,
                    }
                )
                identities.add(identity)
                video_stems.add(stem)
                mappings[identity_sha] = resolution
                resolved_scene.append(resolution)
        finally:
            sim.close()
        scene_audit.append(
            {
                "scene_id": first["scene_id"],
                "decision_count": len(resolved_scene),
                "unique_executed_start_count": len(
                    {value["executed_episode_index"] for value in resolved_scene}
                ),
                "remapped_start_count": sum(
                    bool(value["start_remapped_for_goal_island"])
                    for value in resolved_scene
                ),
                "resolutions": resolved_scene,
            }
        )
    expected = int(plan["sample_count"])
    if len(mappings) != expected or len(video_stems) != expected:
        raise RuntimeError(
            f"Preflight count mismatch: mappings={len(mappings)}, "
            f"video_stems={len(video_stems)}, expected={expected}"
        )
    audit = {
        "schema": "nav3r-habitat-start-goal-preflight/v1",
        "status": "passed",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_rule": (
            "geometry_only: planned official start first, then unused official "
            "starts in stable index order, then reused starts; require a logged "
            "goal snapped to the same island and finite geodesic distance"
        ),
        "policy_outputs_used": False,
        "decision_count": len(mappings),
        "unique_logged_decision_count": len(identities),
        "unique_video_stem_count": len(video_stems),
        "all_pairs_finite": True,
        "scenes": scene_audit,
    }
    return mappings, audit


def make_simulator(scene: Path, navmesh: Path, gpu_index: int) -> habitat_sim.Simulator:
    simulator = habitat_sim.SimulatorConfiguration()
    simulator.scene_id = str(scene.resolve())
    simulator.gpu_device_id = int(gpu_index)
    simulator.enable_physics = False

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb.resolution = [256, 256]
    rgb.position = [0.0, 1.5, 0.0]
    rgb.hfov = 90.0

    agent = AgentConfiguration()
    agent.sensor_specifications = [rgb]
    agent.action_space = {
        "move_forward": ActionSpec("move_forward", ActuationSpec(amount=0.25)),
        "turn_left": ActionSpec("turn_left", ActuationSpec(amount=30.0)),
        "turn_right": ActionSpec("turn_right", ActuationSpec(amount=30.0)),
    }
    sim = habitat_sim.Simulator(habitat_sim.Configuration(simulator, [agent]))
    if not sim.pathfinder.is_loaded:
        if not sim.pathfinder.load_nav_mesh(str(navmesh.resolve())):
            sim.close()
            raise RuntimeError(f"Failed to load navmesh: {navmesh}")
    return sim


def run_one(
    *,
    sim: habitat_sim.Simulator,
    episode_plan: dict[str, Any],
    episode: dict[str, Any],
    content: dict[str, Any],
    start_resolution: dict[str, Any],
    policy: str,
    video_path: Path,
    max_steps: int,
    success_distance: float,
    video_stride: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    prediction = episode_plan["policy"][policy]
    agent = sim.get_agent(0)
    state = habitat_sim.AgentState()
    state.position = np.asarray(episode["start_position"], dtype=np.float32)
    state.rotation = quat_from_coeffs(
        np.asarray(episode["start_rotation"], dtype=np.float32)
    )
    agent.set_state(state, reset_sensors=True)
    start = np.asarray(agent.get_state().position, dtype=np.float64)
    island = sim.pathfinder.get_island(start)
    goal_source = episode_plan.get("evaluation_goal_source", "official_objectnav")
    if goal_source == "logged_target_object":
        goals = snapped_goals(
            sim.pathfinder,
            episode_plan["evaluation_goal_positions_xyz"],
            island,
        )
    elif goal_source == "official_objectnav":
        goals = episode_goals(content, episode)
    else:
        raise RuntimeError(f"Unsupported evaluation goal source: {goal_source}")
    initial_distance = geodesic_distance(sim.pathfinder, start, goals)
    requested_target = np.asarray(prediction["target_world_xyz"], dtype=np.float32)
    snapped_target = sim.pathfinder.snap_point(requested_target, island_index=island)
    target_valid = bool(np.isfinite(snapped_target).all())

    observations = sim.get_sensor_observations()
    frames = [
        annotate(
            observations["rgb"],
            [
                f"{policy} | {episode_plan['scene_id']} | ep {episode_plan['episode_id']}",
                f"goal={episode_plan['object_category']} pred={prediction['candidate_type']}",
            ],
        )
    ]
    path_length = 0.0
    collisions = 0
    steps = 0
    execution_error = None
    if target_valid:
        follower = habitat_sim.GreedyGeodesicFollower(
            sim.pathfinder,
            agent,
            forward_key="move_forward",
            left_key="turn_left",
            right_key="turn_right",
        )
        try:
            actions = follower.find_path(snapped_target)
        except Exception as error:  # Habitat exposes several C++ error types
            actions = []
            execution_error = f"{type(error).__name__}: {error}"
        if actions is None:
            actions = []
        previous = np.asarray(agent.get_state().position, dtype=np.float64)
        for action in actions:
            if action is None or steps >= max_steps:
                break
            observations = sim.step(action)
            current = np.asarray(agent.get_state().position, dtype=np.float64)
            step_distance = float(np.linalg.norm(current - previous))
            path_length += step_distance
            # `Simulator.previous_step_collided` is not part of the official
            # Habitat-Sim 0.3.3 Python API.  Newer wrappers expose it, while
            # 0.3.3 requires inferring a blocked forward body action from the
            # unchanged agent position.  Rotation actions are never counted.
            if hasattr(sim, "previous_step_collided"):
                step_collided = bool(sim.previous_step_collided)
            else:
                action_name = str(getattr(action, "name", action)).lower()
                step_collided = (
                    "move_forward" in action_name and step_distance <= 1.0e-6
                )
            previous = current
            collisions += int(step_collided)
            steps += 1
            if steps % max(1, video_stride) == 0:
                frames.append(
                    annotate(
                        observations["rgb"],
                        [
                            f"{policy} | {episode_plan['scene_id']} | ep {episode_plan['episode_id']}",
                            f"goal={episode_plan['object_category']} step={steps} collisions={collisions}",
                        ],
                    )
                )
    else:
        execution_error = "selected target could not be snapped to the start island"

    final_position = np.asarray(agent.get_state().position, dtype=np.float64)
    final_distance = geodesic_distance(sim.pathfinder, final_position, goals)
    chose_object = prediction["decision_prediction"] == 1
    success = bool(
        chose_object
        and math.isfinite(final_distance)
        and final_distance <= success_distance
    )
    spl = (
        float(initial_distance / max(initial_distance, path_length, 1.0e-8))
        if success and math.isfinite(initial_distance)
        else 0.0
    )
    frames.append(
        annotate(
            sim.get_sensor_observations()["rgb"],
            [
                f"{policy} | success={int(success)} spl={spl:.3f}",
                f"final_dtg={final_distance:.3f}m steps={steps} collisions={collisions}",
            ],
        )
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        video_path,
        fps=6,
        codec="libx264",
        quality=7,
        macro_block_size=16,
    ) as writer:
        for frame in frames:
            writer.append_data(frame)
    if not video_path.is_file() or video_path.stat().st_size == 0:
        raise RuntimeError(f"Video was not written: {video_path}")
    return {
        "policy": policy,
        "scene_id": episode_plan["scene_id"],
        "official_scene_id": episode_plan["official_scene_id"],
        "episode_index": episode_plan["episode_index"],
        "episode_id": episode_plan["episode_id"],
        "planned_start_episode_index": start_resolution["planned_episode_index"],
        "planned_start_episode_id": start_resolution["planned_episode_id"],
        "executed_start_episode_index": start_resolution["executed_episode_index"],
        "executed_start_episode_id": start_resolution["executed_episode_id"],
        "start_remapped_for_goal_island": start_resolution[
            "start_remapped_for_goal_island"
        ],
        "logged_decision_identity": start_resolution["logged_decision_identity"],
        "logged_decision_identity_sha256": start_resolution[
            "logged_decision_identity_sha256"
        ],
        "object_category": episode_plan["object_category"],
        "evaluation_goal_source": goal_source,
        "official_objectnav_goal_used": bool(
            episode_plan.get("official_objectnav_goal_used", True)
        ),
        "success": int(success),
        "spl": spl,
        "initial_geodesic_distance_m": initial_distance,
        "final_geodesic_distance_m": final_distance,
        "path_length_m": path_length,
        "steps": steps,
        "collisions": collisions,
        "runtime_seconds": time.perf_counter() - started,
        "decision_prediction": prediction["decision_prediction"],
        "candidate_type": prediction["candidate_type"],
        "ground_correct_logged": prediction["ground_correct"],
        "joint_correct_logged": prediction["joint_correct"],
        "requested_target_xyz": prediction["target_world_xyz"],
        "snapped_target_xyz": [float(value) for value in snapped_target]
        if target_valid
        else None,
        "target_valid": target_valid,
        "execution_error": execution_error,
        "video_path": str(video_path.resolve()),
        "video_sha256": sha256_file(video_path),
        "video_size_bytes": video_path.stat().st_size,
    }


def aggregate(records: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        grouped[record["policy"]].append(record)
    output = {}
    for policy in POLICIES:
        values = grouped[policy]
        if not values:
            raise RuntimeError(f"No records for policy {policy}")
        output[policy] = {
            "episode_count": len(values),
            "success_rate": float(np.mean([value["success"] for value in values])),
            "spl": float(np.mean([value["spl"] for value in values])),
            "mean_final_distance_m": float(
                np.mean([value["final_geodesic_distance_m"] for value in values])
            ),
            "mean_path_length_m": float(
                np.mean([value["path_length_m"] for value in values])
            ),
            "mean_steps": float(np.mean([value["steps"] for value in values])),
            "mean_collisions": float(
                np.mean([value["collisions"] for value in values])
            ),
            "mean_runtime_seconds": float(
                np.mean([value["runtime_seconds"] for value in values])
            ),
            "video_count": sum(bool(value["video_size_bytes"]) for value in values),
        }
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--success-distance", type=float, default=0.25)
    parser.add_argument("--video-stride", type=int, default=2)
    args = parser.parse_args()

    plan = json.loads(args.plan.read_text(encoding="utf-8"))
    if plan.get("schema") != "nav3r-habitat-logged-candidate-plan/v1":
        raise RuntimeError("Unexpected plan schema")
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    mappings, preflight = preflight_start_goal_mapping(
        plan=plan, gpu_index=args.gpu_index
    )
    preflight_path = output_root.parent / "start_goal_preflight.json"
    write_json_atomic(preflight_path, preflight)
    records: list[dict[str, Any]] = []
    for scene_plan in plan["scenes"]:
        if not scene_plan["episodes"]:
            continue
        first = scene_plan["episodes"][0]
        scene = Path(first["scene_path"])
        navmesh = Path(first["navmesh_path"])
        content_path = Path(first["objectnav_content_path"])
        content = load_content(content_path)
        episodes = content["episodes"]
        sim = make_simulator(scene, navmesh, args.gpu_index)
        try:
            for episode_plan in scene_plan["episodes"]:
                _, identity_sha = logged_decision_identity(episode_plan)
                start_resolution = mappings[identity_sha]
                episode = episodes[int(start_resolution["executed_episode_index"])]
                for policy in POLICIES:
                    video_path = (
                        output_root
                        / "videos"
                        / policy
                        / f"{start_resolution['video_stem']}.mp4"
                    )
                    records.append(
                        run_one(
                            sim=sim,
                            episode_plan=episode_plan,
                            episode=episode,
                            content=content,
                            start_resolution=start_resolution,
                            policy=policy,
                            video_path=video_path,
                            max_steps=args.max_steps,
                            success_distance=args.success_distance,
                            video_stride=args.video_stride,
                        )
                    )
        finally:
            sim.close()

    expected = int(plan["sample_count"]) * len(POLICIES)
    if len(records) != expected:
        raise RuntimeError(f"record count {len(records)} != expected {expected}")
    keys = sorted(records[0])
    csv_path = output_root / "episode_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=keys)
        writer.writeheader()
        writer.writerows(records)
    jsonl_path = output_root / "episode_metrics.jsonl"
    jsonl_path.write_text(
        "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
        encoding="utf-8",
    )
    metrics = aggregate(records)
    baseline = metrics["baseline"]
    ensemble = metrics["ensemble"]
    individual_positive = sum(
        metrics[name]["success_rate"] > baseline["success_rate"]
        or metrics[name]["spl"] > baseline["spl"]
        for name in ("seed42", "seed123", "seed777")
    )
    acceptance = plan["acceptance_predeclared"]
    checks = {
        "ensemble_sr_gain": ensemble["success_rate"] - baseline["success_rate"],
        "ensemble_spl_gain": ensemble["spl"] - baseline["spl"],
        "ensemble_sr_gate": ensemble["success_rate"] - baseline["success_rate"]
        >= float(acceptance["minimum_sr_gain"]),
        "ensemble_spl_gate": ensemble["spl"] - baseline["spl"]
        >= float(acceptance["minimum_spl_gain"]),
        "individual_positive_count": individual_positive,
        "individual_robustness_gate": individual_positive
        >= int(acceptance["individual_seed_positive_sr_or_spl"]),
        "videos_complete": all(
            value["video_count"] == value["episode_count"] for value in metrics.values()
        ),
        "paired_episode_count": all(
            value["episode_count"] == plan["sample_count"] for value in metrics.values()
        ),
    }
    accepted = all(
        bool(checks[key])
        for key in (
            "ensemble_sr_gate",
            "ensemble_spl_gate",
            "individual_robustness_gate",
            "videos_complete",
            "paired_episode_count",
        )
    )
    result = {
        "schema": "nav3r-habitat-logged-navigation-result/v1",
        "status": "accepted" if accepted else "needs_optimization",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "metric_scope": "habitat_sim_recorded_candidate_logged_goal_oracle_low_level",
        "online_rgb_perception_validated": False,
        "sr_spl_claim_scope": (
            "SR/SPL are valid for exact-unseen logged target objects and frozen "
            "recorded candidates executed from paired Habitat starts with an oracle "
            "low-level controller. They are neither official ObjectNav-v2 nor full "
            "sensor-to-action MTU3D results."
        ),
        "plan": str(args.plan.resolve()),
        "plan_sha256": sha256_file(args.plan),
        "habitat_sim_version": getattr(habitat_sim, "__version__", "0.3.3"),
        "gpu_index": args.gpu_index,
        "success_distance_m": args.success_distance,
        "max_steps": args.max_steps,
        "aggregate": metrics,
        "acceptance_predeclared": acceptance,
        "acceptance_checks": checks,
        "artifacts": {
            "start_goal_preflight": str(preflight_path.resolve()),
            "episode_csv": str(csv_path),
            "episode_jsonl": str(jsonl_path),
            "video_root": str((output_root / "videos").resolve()),
            "video_count": len(records),
        },
    }
    write_json_atomic(output_root / "result.json", result)
    print(json.dumps({"status": result["status"], "aggregate": metrics}))


if __name__ == "__main__":
    main()
