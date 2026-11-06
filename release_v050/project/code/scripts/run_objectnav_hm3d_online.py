#!/usr/bin/env python3
"""Paired online ObjectNav test on official HM3D ObjectNav-v2 episodes.

The policy boundary is explicit: official goal coordinates are loaded only by
the evaluator for DTG/SR/SPL/SoftSPL.  CorrectNav receives the official target
category and RGB history.  The Nav3R variant additionally receives RGB-D and
simulator odometry to maintain a causal cumulative colored point cloud, runs a
frozen Sonata/PTv3 encoder every decision step, and applies target-coordinate-
free collision/loop corrections to CorrectNav's predicted action.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import inspect
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

import habitat_sim
import imageio.v2 as imageio
import numpy as np
from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
from habitat_sim.utils.common import quat_from_coeffs

from nav3r.navigation.objectnav_online import (
    CumulativeRGBDMap,
    OBJECTNAV_ACTIONS,
    RGBDMapConfig,
    cosine_scene_change,
    objectnav_metrics,
    opengl_c2w_to_opencv_w2c,
    review_objectnav_action,
    sensor_pose_c2w_opengl,
)

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None


POLICIES = ("correctnav_rgb", "nav3r_ptv3_correctnav")
SONATA_SOURCE_COMMIT = "18c09ff8d713494f78a8213792262b910977a65d"
SONATA_CHECKPOINT_SHA256 = (
    "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
)
ACTION_TO_SIM = {
    "MOVE_FORWARD": "move_forward",
    "TURN_LEFT": "turn_left",
    "TURN_RIGHT": "turn_right",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json_atomic(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def sha256_if_file(path: Path) -> str | None:
    return sha256_file(path) if path.is_file() else None


def load_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def normalize_category(category: str) -> str:
    return {
        "tv_monitor": "television",
        "sofa": "sofa",
        "plant": "indoor plant",
    }.get(str(category), str(category).replace("_", " "))


def policy_instruction(category: str) -> str:
    target = normalize_category(category)
    return (
        f"Find and navigate to a {target}. Explore the indoor environment as "
        f"needed, avoid obstacles, approach the {target}, and Stop only when "
        f"you believe you are next to it."
    )


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)


def scene_token_from_path(value: str) -> str:
    name = Path(str(value)).name
    if name.endswith(".basis.glb"):
        return name[: -len(".basis.glb")]
    return name.split(".")[0]


def episode_identity(
    *, split: str, scene_id: str, episode_index: int, episode: Mapping[str, Any]
) -> str:
    return canonical_sha(
        {
            "dataset": "HM3D ObjectNav-v2",
            "split": split,
            "scene_id": scene_id,
            "episode_index": int(episode_index),
            "episode_id": str(episode.get("episode_id", episode_index)),
            "object_category": str(episode["object_category"]),
        }
    )


def collect_official_episodes(dataset_root: Path, split: str) -> list[dict[str, Any]]:
    content_root = dataset_root / split / "content"
    if not content_root.is_dir():
        raise FileNotFoundError(f"ObjectNav content directory missing: {content_root}")
    candidates: list[dict[str, Any]] = []
    for content_path in sorted(content_root.glob("*.json.gz")):
        scene_id = content_path.name.removesuffix(".json.gz")
        content = load_gzip_json(content_path)
        for episode_index, episode in enumerate(content.get("episodes", [])):
            category = str(episode.get("object_category", ""))
            if not category:
                continue
            identity = episode_identity(
                split=split,
                scene_id=scene_id,
                episode_index=episode_index,
                episode=episode,
            )
            candidates.append(
                {
                    "identity_sha256": identity,
                    "scene_id": scene_id,
                    "episode_index": episode_index,
                    "episode_id": str(episode.get("episode_id", episode_index)),
                    "object_category": category,
                    "content_path": str(content_path.resolve()),
                }
            )
    if not candidates:
        raise RuntimeError(f"No official episodes found under {content_root}")
    return candidates


def balanced_episode_selection(
    candidates: list[dict[str, Any]], *, count: int, seed: int
) -> list[dict[str, Any]]:
    if count < 1:
        raise ValueError("episode count must be positive")
    by_category: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_category.setdefault(candidate["object_category"], []).append(candidate)
    expected_categories = {"chair", "bed", "plant", "toilet", "tv_monitor", "sofa"}
    if set(by_category) != expected_categories:
        raise RuntimeError(
            f"Unexpected ObjectNav categories: {sorted(by_category)}"
        )
    for category, values in by_category.items():
        values.sort(
            key=lambda item: hashlib.sha256(
                f"{seed}|{category}|{item['identity_sha256']}".encode("utf-8")
            ).hexdigest()
        )

    selected: list[dict[str, Any]] = []
    selected_identities: set[str] = set()
    selected_scenes: set[str] = set()
    positions = {category: 0 for category in sorted(by_category)}
    categories = sorted(by_category)
    while len(selected) < min(count, len(candidates)):
        progressed = False
        for category in categories:
            values = by_category[category]
            if not values or len(selected) >= count:
                continue
            start = positions[category]
            choice_index = None
            for index in range(start, len(values)):
                candidate = values[index]
                if (
                    candidate["identity_sha256"] not in selected_identities
                    and candidate["scene_id"] not in selected_scenes
                ):
                    choice_index = index
                    break
            if choice_index is None:
                for index in range(start, len(values)):
                    if values[index]["identity_sha256"] not in selected_identities:
                        choice_index = index
                        break
            if choice_index is None:
                continue
            values[start], values[choice_index] = values[choice_index], values[start]
            candidate = dict(values[start])
            positions[category] += 1
            selected.append(candidate)
            selected_identities.add(candidate["identity_sha256"])
            selected_scenes.add(candidate["scene_id"])
            progressed = True
        if not progressed:
            break
    if len(selected) != min(count, len(candidates)):
        raise RuntimeError(f"Selected {len(selected)} episodes, requested {count}")
    selected.sort(key=lambda item: (item["scene_id"], item["episode_index"]))
    return selected


def resolve_scene_assets(scene_root: Path, scene_id: str) -> tuple[Path, Path]:
    directories = sorted((scene_root / "val").glob(f"*-{scene_id}"))
    if len(directories) != 1:
        raise RuntimeError(
            f"Expected one HM3D val directory for {scene_id}, found {len(directories)}"
        )
    directory = directories[0]
    scene = directory / f"{scene_id}.basis.glb"
    navmesh = directory / f"{scene_id}.basis.navmesh"
    if not scene.is_file() or not navmesh.is_file():
        raise FileNotFoundError(f"Scene/navmesh missing under {directory}")
    return scene.resolve(), navmesh.resolve()


def episode_goal_positions(
    content: Mapping[str, Any], episode: Mapping[str, Any]
) -> list[list[float]]:
    raw_goals = episode.get("goals")
    if not raw_goals:
        goals_by_category = content.get("goals_by_category", {})
        key = episode.get("goals_key")
        if key in goals_by_category:
            raw_goals = goals_by_category[key]
        else:
            category = str(episode.get("object_category", ""))
            matches = [
                goals
                for goal_key, goals in goals_by_category.items()
                if goal_key == category or goal_key.endswith("_" + category)
            ]
            if len(matches) != 1:
                raise RuntimeError(
                    f"Cannot uniquely resolve official goals for category={category}"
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
        raise RuntimeError("Official episode has no evaluation viewpoints")
    return positions


def geodesic_distance(pathfinder: Any, start: np.ndarray, goals: list[list[float]]) -> float:
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_ends = np.asarray(goals, dtype=np.float32)
    if not pathfinder.find_path(path):
        return float("inf")
    return float(path.geodesic_distance)


def make_simulator(
    *, scene: Path, navmesh: Path, gpu_index: int, sensor_size: int, hfov_deg: float
) -> habitat_sim.Simulator:
    simulator = habitat_sim.SimulatorConfiguration()
    simulator.scene_id = str(scene)
    simulator.gpu_device_id = int(gpu_index)
    simulator.enable_physics = False

    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb.resolution = [int(sensor_size), int(sensor_size)]
    rgb.position = [0.0, 1.5, 0.0]
    rgb.hfov = float(hfov_deg)

    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    depth.resolution = [int(sensor_size), int(sensor_size)]
    depth.position = [0.0, 1.5, 0.0]
    depth.hfov = float(hfov_deg)
    depth.near = 0.05
    depth.far = 5.0
    depth.normalize_depth = False

    agent = AgentConfiguration()
    agent.sensor_specifications = [rgb, depth]
    agent.action_space = {
        "move_forward": ActionSpec("move_forward", ActuationSpec(amount=0.25)),
        "turn_left": ActionSpec("turn_left", ActuationSpec(amount=30.0)),
        "turn_right": ActionSpec("turn_right", ActuationSpec(amount=30.0)),
    }
    sim = habitat_sim.Simulator(habitat_sim.Configuration(simulator, [agent]))
    if not sim.pathfinder.is_loaded and not sim.pathfinder.load_nav_mesh(str(navmesh)):
        sim.close()
        raise RuntimeError(f"Could not load navmesh: {navmesh}")
    return sim


def run_geometry_preflight(
    *,
    selection: list[dict[str, Any]],
    scene_root: Path,
    gpu_index: int,
    sensor_size: int,
    hfov_deg: float,
) -> dict[str, Any]:
    """Validate official view-point distances without loading either policy."""
    records: list[dict[str, Any]] = []
    simulator = None
    try:
        for selected in selection:
            if simulator is not None:
                simulator.close()
                simulator = None
            content_path = Path(selected["content_path"])
            content = load_gzip_json(content_path)
            episode = content["episodes"][int(selected["episode_index"])]
            scene, navmesh = resolve_scene_assets(scene_root, selected["scene_id"])
            simulator = make_simulator(
                scene=scene,
                navmesh=navmesh,
                gpu_index=gpu_index,
                sensor_size=sensor_size,
                hfov_deg=hfov_deg,
            )
            initial_state = habitat_sim.AgentState()
            initial_state.position = np.asarray(
                episode["start_position"], dtype=np.float32
            )
            initial_state.rotation = quat_from_coeffs(
                np.asarray(episode["start_rotation"], dtype=np.float32)
            )
            simulator.get_agent(0).set_state(initial_state, reset_sensors=True)
            initial_position = np.asarray(
                simulator.get_agent(0).get_state().position, dtype=np.float64
            )
            goals = episode_goal_positions(content, episode)
            runtime_distance = geodesic_distance(
                simulator.pathfinder, initial_position, goals
            )
            runtime_distance_is_finite = math.isfinite(runtime_distance)
            dataset_distance = episode.get("info", {}).get("geodesic_distance")
            if dataset_distance is not None:
                dataset_distance = float(dataset_distance)
            records.append(
                {
                    "status": (
                        "complete" if runtime_distance_is_finite else "unreachable"
                    ),
                    "episode_identity_sha256": selected["identity_sha256"],
                    "scene_id": selected["scene_id"],
                    "episode_id": selected["episode_id"],
                    "object_category": selected["object_category"],
                    "official_view_point_count": len(goals),
                    "runtime_initial_dtg_m": (
                        runtime_distance if runtime_distance_is_finite else None
                    ),
                    "dataset_initial_dtg_m": dataset_distance,
                    "absolute_error_m": (
                        abs(runtime_distance - dataset_distance)
                        if dataset_distance is not None and runtime_distance_is_finite
                        else None
                    ),
                    "scene_path": str(scene),
                    "navmesh_path": str(navmesh),
                }
            )
    finally:
        if simulator is not None:
            simulator.close()

    errors = [
        float(record["absolute_error_m"])
        for record in records
        if record["absolute_error_m"] is not None
    ]
    invalid_records = [record for record in records if record["status"] != "complete"]
    return {
        "schema": "nav3r-hm3d-objectnav-geometry-preflight/v1",
        "status": "complete" if not invalid_records else "incomplete",
        "episode_count": len(records),
        "valid_episode_count": len(records) - len(invalid_records),
        "invalid_episode_count": len(invalid_records),
        "distance_to": "VIEW_POINTS",
        "metric_initial_dtg_source": "runtime_geodesic_to_official_view_points",
        "dataset_info_geodesic_distance_role": "audit_only_not_used_for_metrics",
        "dataset_initial_dtg_mean_absolute_error_m": (
            float(np.mean(errors)) if errors else None
        ),
        "dataset_initial_dtg_max_absolute_error_m": max(errors) if errors else None,
        "episodes": records,
    }


def annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    rgb = np.asarray(frame, dtype=np.uint8)[..., :3]
    if Image is None:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    overlay_height = min(image.height, 8 + 14 * len(lines))
    draw.rectangle((0, 0, image.width, overlay_height), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((5, 3 + 14 * index), str(line), fill=(255, 255, 255))
    return np.asarray(image)


class PTV3Sidecar:
    def __init__(
        self,
        *,
        python: Path,
        worker_script: Path,
        project_root: Path,
        sonata_root: Path,
        sonata_checkpoint: Path,
        expected_sonata_sha256: str,
        request_root: Path,
    ) -> None:
        request_root.mkdir(parents=True, exist_ok=True)
        self.request_root = request_root.resolve()
        self.counter = 0
        self.stderr_path = self.request_root / "ptv3_worker.stderr.log"
        self.stderr_handle = self.stderr_path.open("a", encoding="utf-8")
        environment = dict(os.environ)
        python_paths = [str(project_root.resolve()), str(sonata_root.resolve())]
        if environment.get("PYTHONPATH"):
            python_paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(python_paths)
        self.process = subprocess.Popen(
            [
                str(python.resolve()),
                str(worker_script.resolve()),
                "--sonata-checkpoint",
                str(sonata_checkpoint.resolve()),
                "--expected-sonata-sha256",
                expected_sonata_sha256,
            ],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr_handle,
            text=True,
            bufsize=1,
            cwd=str(project_root.resolve()),
            env=environment,
        )
        self.ready = self._read_message(expected_type="ready")
        if self.ready.get("status") != "complete":
            raise RuntimeError(f"PTv3 worker did not become ready: {self.ready}")

    def _read_message(self, *, expected_type: str) -> dict[str, Any]:
        if self.process.stdout is None:
            raise RuntimeError("PTv3 worker stdout is unavailable")
        for _ in range(1000):
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"PTv3 worker exited before {expected_type}; rc={self.process.poll()}"
                )
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == expected_type:
                return payload
        raise RuntimeError(f"PTv3 worker emitted too many non-{expected_type} lines")

    def encode(
        self,
        *,
        world_points: np.ndarray,
        colors: np.ndarray,
        confidence: np.ndarray,
        pose_c2w_opengl: np.ndarray,
    ) -> dict[str, Any]:
        from nav3r.integration.ptv3_bridge import (
            PTV3PreprocessConfig,
            prepare_ptv3_point_dict,
        )
        from nav3r.integration.sonata_bridge import (
            prepare_sonata_from_ptv3_point_dict,
        )

        preprocess_config = PTV3PreprocessConfig(
            grid_size_m=0.05,
            max_points=131_072,
            min_points=128,
            min_confidence=1e-5,
            confidence_percentile=0.0,
            max_range_m=12.0,
        )
        canonical = prepare_ptv3_point_dict(
            world_points=world_points,
            confidence=confidence,
            extrinsic_w2c=opengl_c2w_to_opencv_w2c(pose_c2w_opengl),
            colors=colors,
            config=preprocess_config,
        )
        prepared = prepare_sonata_from_ptv3_point_dict(
            canonical,
            config=preprocess_config,
            normal_neighbors=16,
        )
        request_id = f"{os.getpid()}-{self.counter:06d}"
        self.counter += 1
        input_path = self.request_root / f"{request_id}.npz"
        np.savez(
            input_path,
            **{
                key: prepared[key]
                for key in (
                    "coord",
                    "grid_coord",
                    "feat",
                    "batch",
                    "offset",
                    "confidence",
                    "agent_coord",
                )
            },
        )
        try:
            if self.process.stdin is None:
                raise RuntimeError("PTv3 worker stdin is unavailable")
            self.process.stdin.write(
                json.dumps({"id": request_id, "input_npz": str(input_path)}) + "\n"
            )
            self.process.stdin.flush()
            response = self._read_message(expected_type="result")
            if str(response.get("id")) != request_id:
                raise RuntimeError(
                    f"PTv3 response identity mismatch: {response.get('id')} != {request_id}"
                )
            response["preprocess"] = prepared["metadata"]
            return response
        finally:
            input_path.unlink(missing_ok=True)

    def close(self) -> None:
        if self.process.stdin is not None:
            self.process.stdin.close()
        try:
            self.process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.process.terminate()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)
        self.stderr_handle.close()


def load_correctnav_policy(args: argparse.Namespace) -> Any:
    from nav3r.navigation.correctnav_policy import CorrectNavPolicy

    kwargs: dict[str, Any] = {
        "correctnav_root": args.correctnav_root,
        "model_path": args.model_path,
        "device_map": "auto",
        "max_new_tokens": args.max_new_tokens,
    }
    if "vision_tower_path" in inspect.signature(CorrectNavPolicy).parameters:
        kwargs["vision_tower_path"] = args.vision_tower_path
    return CorrectNavPolicy(**kwargs)


def normalize_model_action(actions: Iterable[Any]) -> str:
    for value in actions:
        action = str(value).upper().replace(" ", "_")
        if action in OBJECTNAV_ACTIONS:
            return action
    return "STOP"


def pose_visit_key(agent_state: Any) -> tuple[int, int, int]:
    position = np.asarray(agent_state.position, dtype=np.float64)
    rotation = sensor_pose_c2w_opengl(agent_state)[:3, :3]
    forward = rotation @ np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    yaw = math.atan2(float(forward[0]), float(forward[2]))
    return (
        int(round(float(position[0]) / 0.25)),
        int(round(float(position[2]) / 0.25)),
        int(round(yaw / math.radians(30.0))) % 12,
    )


def run_episode(
    *,
    sim: habitat_sim.Simulator,
    content: Mapping[str, Any],
    episode: Mapping[str, Any],
    selection: Mapping[str, Any],
    policy_name: str,
    correctnav: Any,
    ptv3: PTV3Sidecar | None,
    output_root: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    if policy_name == "nav3r_ptv3_correctnav" and ptv3 is None:
        raise ValueError("Nav3R policy requires a PTv3 sidecar")
    started = time.perf_counter()
    agent = sim.get_agent(0)
    initial_state = habitat_sim.AgentState()
    initial_state.position = np.asarray(episode["start_position"], dtype=np.float32)
    initial_state.rotation = quat_from_coeffs(
        np.asarray(episode["start_rotation"], dtype=np.float32)
    )
    agent.set_state(initial_state, reset_sensors=True)
    observations = sim.get_sensor_observations()
    initial_position = np.asarray(agent.get_state().position, dtype=np.float64)
    goals = episode_goal_positions(content, episode)
    initial_distance = geodesic_distance(sim.pathfinder, initial_position, goals)
    if not math.isfinite(initial_distance):
        raise RuntimeError("Official episode start has non-finite goal distance")
    dataset_initial_distance = episode.get("info", {}).get("geodesic_distance")
    initial_distance_error = None
    if dataset_initial_distance is not None:
        dataset_initial_distance = float(dataset_initial_distance)
        initial_distance_error = abs(initial_distance - dataset_initial_distance)

    category = str(episode["object_category"])
    instruction = policy_instruction(category)
    rgb_history: list[np.ndarray] = [
        np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
    ]
    mapper = CumulativeRGBDMap(
        RGBDMapConfig(
            hfov_deg=args.hfov,
            pixel_stride=args.map_pixel_stride,
            voxel_size_m=args.map_voxel_size,
            maximum_depth_m=5.0,
            maximum_voxels=args.map_max_voxels,
        )
    )
    trace: list[dict[str, Any]] = []
    visit_counts: dict[tuple[int, int, int], int] = {}
    previous_collision = False
    previous_feature: np.ndarray | None = None
    path_length = 0.0
    collision_count = 0
    forward_action_count = 0
    stop_called = False
    ptv3_attempts = 0
    ptv3_successes = 0
    correctnav_seconds = 0.0
    ptv3_seconds = 0.0

    video_path = (
        output_root
        / "videos"
        / policy_name
        / f"{selection['scene_id']}_{safe_name(selection['episode_id'])}_{selection['identity_sha256'][:10]}.mp4"
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        video_path,
        fps=args.video_fps,
        codec="libx264",
        quality=7,
        macro_block_size=16,
    )
    try:
        writer.append_data(
            annotate(
                rgb_history[-1],
                [
                    f"{policy_name} | {selection['scene_id']} | ep={selection['episode_id']}",
                    f"official goal category={category} | START",
                    "goal coordinates: evaluator only, never policy input",
                ],
            )
        )
        for step_index in range(args.max_steps):
            decision_started = time.perf_counter()
            current_state = agent.get_state()
            current_pose = sensor_pose_c2w_opengl(current_state)
            depth = np.asarray(observations["depth"], dtype=np.float32).squeeze()
            map_update = None
            ptv3_summary: dict[str, Any] | None = None
            scene_change = None
            current_feature = None
            if policy_name == "nav3r_ptv3_correctnav":
                map_update = mapper.update(rgb_history[-1], depth, current_pose)
                points, colors, confidence = mapper.arrays()
                ptv3_attempts += 1
                point_started = time.perf_counter()
                try:
                    ptv3_summary = ptv3.encode(
                        world_points=points,
                        colors=colors,
                        confidence=confidence,
                        pose_c2w_opengl=current_pose,
                    )
                except Exception as error:
                    raise RuntimeError(
                        f"PTv3 failed at ObjectNav step {step_index + 1}: {error}"
                    ) from error
                ptv3_seconds += time.perf_counter() - point_started
                if not ptv3_summary.get("valid"):
                    raise RuntimeError(
                        f"PTv3 returned invalid output at ObjectNav step {step_index + 1}: "
                        f"{ptv3_summary.get('error', ptv3_summary)}"
                    )
                ptv3_successes += 1
                current_feature = np.asarray(
                    ptv3_summary.get("global_feature"), dtype=np.float32
                )
                scene_change = cosine_scene_change(previous_feature, current_feature)
                previous_feature = current_feature

            frames = np.stack(rgb_history[-args.max_history_frames :], axis=0)
            policy_started = time.perf_counter()
            policy_output = dict(
                correctnav.predict(
                    images_rgb=frames,
                    instruction=instruction,
                    prediction_horizon=args.prediction_horizon,
                )
            )
            correctnav_seconds += time.perf_counter() - policy_started
            raw_action = normalize_model_action(policy_output.get("actions", []))
            key = pose_visit_key(current_state)
            visit_counts[key] = visit_counts.get(key, 0) + 1
            if policy_name == "nav3r_ptv3_correctnav":
                action_review = review_objectnav_action(
                    raw_action=raw_action,
                    depth_m=depth,
                    step_index=step_index,
                    previous_collision=previous_collision,
                    pose_visit_count=visit_counts[key],
                    ptv3_summary=ptv3_summary,
                    scene_change=scene_change,
                    minimum_stop_steps=args.minimum_stop_steps,
                    forward_clearance_m=args.forward_clearance,
                )
                approved_action = str(action_review["approved_action"])
            else:
                approved_action = raw_action
                action_review = {
                    "raw_action": raw_action,
                    "approved_action": approved_action,
                    "overridden": False,
                    "reasons": [],
                    "goal_coordinates_used": False,
                }

            step_collision = False
            before = np.asarray(current_state.position, dtype=np.float64)
            if approved_action == "STOP":
                stop_called = True
            else:
                observations = sim.step(ACTION_TO_SIM[approved_action])
                after = np.asarray(agent.get_state().position, dtype=np.float64)
                displacement = float(np.linalg.norm(after - before))
                path_length += displacement
                if approved_action == "MOVE_FORWARD":
                    forward_action_count += 1
                    step_collision = displacement <= 1.0e-6
                    collision_count += int(step_collision)
                previous_collision = step_collision
                rgb_history.append(
                    np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
                )

            current_position = np.asarray(agent.get_state().position, dtype=np.float64)
            evaluation_dtg = geodesic_distance(sim.pathfinder, current_position, goals)
            compact_ptv3 = None
            if ptv3_summary is not None:
                compact_ptv3 = {
                    key_name: value
                    for key_name, value in ptv3_summary.items()
                    if key_name not in {"global_feature", "token_locs_agent_xyz"}
                }
            trace.append(
                {
                    "step": step_index + 1,
                    "policy_input": {
                        "official_target_category": category,
                        "rgb_history_frames": int(len(frames)),
                        "depth": policy_name == "nav3r_ptv3_correctnav",
                        "cumulative_point_cloud": policy_name
                        == "nav3r_ptv3_correctnav",
                        "simulator_pose_for_mapping_only": policy_name
                        == "nav3r_ptv3_correctnav",
                        "official_goal_coordinates": False,
                    },
                    "model_text": str(policy_output.get("text", "")),
                    "predicted_actions": [
                        str(value) for value in policy_output.get("actions", [])
                    ],
                    "raw_action": raw_action,
                    "approved_action": approved_action,
                    "action_review": action_review,
                    "collision_event": step_collision,
                    "map_update": map_update,
                    "ptv3": compact_ptv3,
                    "scene_change": scene_change,
                    "evaluation_only_dtg_m": evaluation_dtg,
                    "evaluation_dtg_was_policy_input": False,
                    "policy_runtime": policy_output.get("runtime"),
                    "end_to_end_seconds": time.perf_counter() - decision_started,
                }
            )
            if step_index % max(args.video_stride, 1) == 0 or stop_called:
                display_frame = (
                    rgb_history[-1]
                    if approved_action != "STOP"
                    else np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
                )
                writer.append_data(
                    annotate(
                        display_frame,
                        [
                            f"{policy_name} | goal={category} | step={step_index + 1}",
                            f"raw={raw_action} approved={approved_action} collision={int(step_collision)}",
                            f"eval-only DTG={evaluation_dtg:.3f}m | path={path_length:.2f}m",
                            (
                                f"RGB-D map={len(mapper)} voxels | PTv3={int(bool(ptv3_summary and ptv3_summary.get('valid')))}"
                                if policy_name == "nav3r_ptv3_correctnav"
                                else "RGB-only CorrectNav baseline"
                            ),
                        ],
                    )
                )
            if stop_called:
                break
    finally:
        writer.close()

    final_position = np.asarray(agent.get_state().position, dtype=np.float64)
    final_distance = geodesic_distance(sim.pathfinder, final_position, goals)
    metrics = objectnav_metrics(
        initial_distance_m=initial_distance,
        final_distance_m=final_distance,
        path_length_m=path_length,
        stop_called=stop_called,
        success_distance_m=args.success_distance,
    )
    if not video_path.is_file() or video_path.stat().st_size <= 0:
        raise RuntimeError(f"Video was not written: {video_path}")
    return {
        "schema": "nav3r-hm3d-objectnav-online-episode/v1",
        "status": "complete",
        "dataset": "HM3D ObjectNav-v2 official episodes",
        "split": args.split,
        "episode_identity_sha256": selection["identity_sha256"],
        "scene_id": selection["scene_id"],
        "episode_id": selection["episode_id"],
        "episode_index": int(selection["episode_index"]),
        "object_category": category,
        "policy": policy_name,
        "policy_output_type": "discrete_action",
        "official_goal_coordinates_passed_to_policy": False,
        "official_goal_coordinates_used_for_metrics_only": True,
        "simulator_pose_used_for_rgbd_registration": policy_name
        == "nav3r_ptv3_correctnav",
        "stop_called": stop_called,
        "max_steps_reached": len(trace) >= args.max_steps and not stop_called,
        "steps": len(trace),
        "path_length_m": path_length,
        "initial_dtg_m": initial_distance,
        "initial_dtg_used_for_metrics": "runtime_geodesic_to_official_view_points",
        "dataset_initial_dtg_m": dataset_initial_distance,
        "dataset_initial_dtg_used_for_metrics": False,
        "initial_dtg_absolute_error_m": initial_distance_error,
        "final_dtg_m": final_distance,
        "success": int(metrics["success"]),
        "spl": metrics["spl"],
        "soft_spl": metrics["soft_spl"],
        "collisions": collision_count,
        "forward_actions": forward_action_count,
        "collision_per_action_rate": collision_count / max(len(trace), 1),
        "collision_per_forward_rate": collision_count / max(forward_action_count, 1),
        "action_overrides": sum(int(item["action_review"]["overridden"]) for item in trace),
        "map_frames": mapper.frames_seen,
        "final_map_voxels": len(mapper),
        "ptv3_attempts": ptv3_attempts,
        "ptv3_successes": ptv3_successes,
        "ptv3_success_rate": ptv3_successes / max(ptv3_attempts, 1),
        "correctnav_inference_seconds": correctnav_seconds,
        "ptv3_inference_seconds": ptv3_seconds,
        "runtime_seconds": time.perf_counter() - started,
        "video_path": str(video_path.resolve()),
        "video_size_bytes": video_path.stat().st_size,
        "video_sha256": sha256_file(video_path),
        "trace": trace,
    }


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    records.append(json.loads(line))
    return records


def mean(records: list[Mapping[str, Any]], key: str) -> float | None:
    values = [float(record[key]) for record in records if record.get(key) is not None]
    return float(np.mean(values)) if values else None


def summarize_policy_records(values: list[dict[str, Any]]) -> dict[str, Any]:
    total_steps = sum(int(record["steps"]) for record in values)
    total_forward = sum(int(record["forward_actions"]) for record in values)
    total_collisions = sum(int(record["collisions"]) for record in values)
    return {
        "episode_count": len(values),
        "sr": mean(values, "success"),
        "spl": mean(values, "spl"),
        "soft_spl": mean(values, "soft_spl"),
        "initial_dtg_m": mean(values, "initial_dtg_m"),
        "final_dtg_m": mean(values, "final_dtg_m"),
        "mean_path_length_m": mean(values, "path_length_m"),
        "mean_steps": mean(values, "steps"),
        "collision_per_action_rate": total_collisions / max(total_steps, 1),
        "collision_per_forward_rate": total_collisions / max(total_forward, 1),
        "collision_episode_rate": float(
            np.mean([record["collisions"] > 0 for record in values])
        )
        if values
        else None,
        "mean_action_overrides": mean(values, "action_overrides"),
        "mean_runtime_seconds": mean(values, "runtime_seconds"),
        "ptv3_success_rate": (
            sum(int(record["ptv3_successes"]) for record in values)
            / max(sum(int(record["ptv3_attempts"]) for record in values), 1)
        ),
        "video_count": sum(int(record["video_size_bytes"] > 0) for record in values),
    }


def aggregate_records(
    records: list[dict[str, Any]], manifest: Mapping[str, Any]
) -> dict[str, Any]:
    complete = [record for record in records if record.get("status") == "complete"]
    errors = [record for record in records if record.get("status") == "error"]
    deduplicated: dict[tuple[str, str], dict[str, Any]] = {}
    for record in complete:
        key = (str(record["episode_identity_sha256"]), str(record["policy"]))
        if key in deduplicated:
            raise RuntimeError(f"Duplicate completed episode-policy identity: {key}")
        deduplicated[key] = record
    complete = list(deduplicated.values())
    initial_distance_audit_records = [
        record for record in complete if record["policy"] == "correctnav_rgb"
    ]
    initial_distance_errors = [
        float(record["initial_dtg_absolute_error_m"])
        for record in initial_distance_audit_records
        if record.get("initial_dtg_absolute_error_m") is not None
    ]
    policy_summary: dict[str, Any] = {}
    category_summary: dict[str, dict[str, Any]] = {}
    for policy in POLICIES:
        values = [record for record in complete if record["policy"] == policy]
        policy_summary[policy] = summarize_policy_records(values)
        category_summary[policy] = {
            category: summarize_policy_records(
                [record for record in values if record["object_category"] == category]
            )
            for category in sorted(
                {str(record["object_category"]) for record in complete}
            )
        }

    baseline = policy_summary["correctnav_rgb"]
    nav3r = policy_summary["nav3r_ptv3_correctnav"]
    paired_identities = sorted(
        set(
            record["episode_identity_sha256"]
            for record in complete
            if record["policy"] == "correctnav_rgb"
        )
        & set(
            record["episode_identity_sha256"]
            for record in complete
            if record["policy"] == "nav3r_ptv3_correctnav"
        )
    )
    deltas = {
        "paired_episode_count": len(paired_identities),
        "sr_pp": (
            100.0 * (float(nav3r["sr"]) - float(baseline["sr"]))
            if nav3r["sr"] is not None and baseline["sr"] is not None
            else None
        ),
        "spl": (
            float(nav3r["spl"]) - float(baseline["spl"])
            if nav3r["spl"] is not None and baseline["spl"] is not None
            else None
        ),
        "soft_spl": (
            float(nav3r["soft_spl"]) - float(baseline["soft_spl"])
            if nav3r["soft_spl"] is not None and baseline["soft_spl"] is not None
            else None
        ),
        "final_dtg_m": (
            float(nav3r["final_dtg_m"]) - float(baseline["final_dtg_m"])
            if nav3r["final_dtg_m"] is not None
            and baseline["final_dtg_m"] is not None
            else None
        ),
        "collision_per_action_rate": (
            float(nav3r["collision_per_action_rate"])
            - float(baseline["collision_per_action_rate"])
        ),
    }
    expected_per_policy = int(manifest["episode_count"])
    complete_expected = all(
        policy_summary[policy]["episode_count"] == expected_per_policy
        and policy_summary[policy]["video_count"] == expected_per_policy
        for policy in POLICIES
    )
    complete_expected = complete_expected and all(
        int(record["ptv3_attempts"]) == int(record["steps"])
        and int(record["ptv3_successes"]) == int(record["ptv3_attempts"])
        for record in complete
        if record["policy"] == "nav3r_ptv3_correctnav"
    )
    return {
        "schema": "nav3r-hm3d-objectnav-online-result/v1",
        "status": "complete" if complete_expected and not errors else "incomplete",
        "metric_scope": "official_hm3d_objectnav_v2_small_sample_online_sensor_to_action",
        "official_goal_coordinates_passed_to_policy": False,
        "simulator_pose_used_for_rgbd_registration": True,
        "leaderboard_claim": False,
        "episode_count_per_policy": expected_per_policy,
        "records_complete": len(complete),
        "records_error": len(errors),
        "initial_distance_audit": {
            "distance_to": "VIEW_POINTS",
            "metric_initial_dtg_source": "runtime_geodesic_to_official_view_points",
            "dataset_info_geodesic_distance_role": "audit_only_not_used_for_metrics",
            "dataset_initial_dtg_mean_absolute_error_m": (
                float(np.mean(initial_distance_errors))
                if initial_distance_errors
                else None
            ),
            "dataset_initial_dtg_max_absolute_error_m": (
                max(initial_distance_errors) if initial_distance_errors else None
            ),
        },
        "aggregate": policy_summary,
        "aggregate_by_category": category_summary,
        "paired_delta_nav3r_minus_correctnav": deltas,
        "selection_manifest_sha256": canonical_sha(manifest),
    }


def write_flat_csv(path: Path, records: list[dict[str, Any]]) -> None:
    columns = [
        "status",
        "episode_identity_sha256",
        "scene_id",
        "episode_id",
        "object_category",
        "policy",
        "success",
        "spl",
        "soft_spl",
        "initial_dtg_m",
        "dataset_initial_dtg_m",
        "initial_dtg_absolute_error_m",
        "final_dtg_m",
        "path_length_m",
        "steps",
        "collisions",
        "collision_per_action_rate",
        "action_overrides",
        "ptv3_attempts",
        "ptv3_successes",
        "runtime_seconds",
        "video_path",
        "video_sha256",
    ]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def selected_policies(value: str) -> tuple[str, ...]:
    return POLICIES if value == "both" else (value,)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "val_mini"), default="val")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--correctnav-root", type=Path)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--vision-tower-path", type=Path)
    parser.add_argument("--ptv3-python", type=Path)
    parser.add_argument("--ptv3-worker", type=Path)
    parser.add_argument("--sonata-root", type=Path)
    parser.add_argument("--sonata-checkpoint", type=Path)
    parser.add_argument("--sonata-sha256", default="")
    parser.add_argument("--policy", choices=("both",) + POLICIES, default="both")
    parser.add_argument("--episode-count", type=int, default=12)
    parser.add_argument("--selection-seed", type=int, default=20260814)
    parser.add_argument("--exclude-episode-identity", action="append", default=[])
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=200)
    parser.add_argument("--success-distance", type=float, default=0.1)
    parser.add_argument("--sensor-size", type=int, default=384)
    parser.add_argument("--hfov", type=float, default=90.0)
    parser.add_argument("--max-history-frames", type=int, default=8)
    parser.add_argument("--prediction-horizon", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--minimum-stop-steps", type=int, default=12)
    parser.add_argument("--forward-clearance", type=float, default=0.45)
    parser.add_argument("--map-pixel-stride", type=int, default=8)
    parser.add_argument("--map-voxel-size", type=float, default=0.05)
    parser.add_argument("--map-max-voxels", type=int, default=131_072)
    parser.add_argument("--video-fps", type=int, default=6)
    parser.add_argument("--video-stride", type=int, default=2)
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument("--preflight-only", action="store_true")
    parser.add_argument("--aggregate-only", action="store_true")
    return parser.parse_args()


def require_paths(args: argparse.Namespace) -> None:
    required = {
        "project root": args.project_root,
        "dataset root": args.dataset_root,
        "scene root": args.scene_root,
    }
    if not args.selection_only and not args.preflight_only and not args.aggregate_only:
        required.update(
            {
                "CorrectNav source": args.correctnav_root,
                "CorrectNav model": args.model_path,
                "CorrectNav vision tower": args.vision_tower_path,
            }
        )
    if (
        "nav3r_ptv3_correctnav" in selected_policies(args.policy)
        and not args.selection_only
        and not args.preflight_only
        and not args.aggregate_only
    ):
        required.update(
            {
                "PTv3 Python": args.ptv3_python,
                "PTv3 worker": args.ptv3_worker,
                "Sonata source": args.sonata_root,
                "Sonata checkpoint": args.sonata_checkpoint,
            }
        )
    missing = [name for name, path in required.items() if path is None or not path.exists()]
    if missing:
        raise FileNotFoundError(f"Required paths missing: {missing}")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("shard index must be in [0, num_shards)")


def main() -> None:
    args = parse_args()
    require_paths(args)
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    candidates = collect_official_episodes(args.dataset_root.resolve(), args.split)
    excluded_identities = set(args.exclude_episode_identity)
    eligible_candidates = [
        candidate
        for candidate in candidates
        if candidate["identity_sha256"] not in excluded_identities
    ]
    selection = balanced_episode_selection(
        eligible_candidates, count=args.episode_count, seed=args.selection_seed
    )
    manifest = {
        "schema": "nav3r-hm3d-objectnav-online-selection/v1",
        "dataset": "HM3D ObjectNav-v2 official episodes",
        "split": args.split,
        "selection_seed": args.selection_seed,
        "selection_rule": "category-round-robin, seeded SHA order, prefer unique scenes",
        "candidate_episode_count": len(candidates),
        "eligible_episode_count": len(eligible_candidates),
        "excluded_episode_identities": sorted(excluded_identities),
        "episode_count": len(selection),
        "episodes": selection,
        "policy_input_boundary": {
            "target_category": True,
            "rgb": True,
            "depth_and_cumulative_point_cloud_for_nav3r": True,
            "simulator_pose_for_mapping_only": True,
            "official_goal_coordinates": False,
        },
        "metric_boundary": {
            "distance_to": "VIEW_POINTS",
            "initial_dtg_source": "runtime_geodesic_to_official_view_points",
            "dataset_info_geodesic_distance_role": "audit_only_not_used_for_metrics",
        },
    }
    manifest_path = output_root / "selection_manifest.json"
    if manifest_path.is_file():
        existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if canonical_sha(existing_manifest) != canonical_sha(manifest):
            raise RuntimeError(
                "Existing selection manifest differs from the requested protocol"
            )
    else:
        write_json_atomic(manifest_path, manifest)
    if args.selection_only:
        print(json.dumps({"status": "selection_complete", "episodes": len(selection)}))
        return

    if args.preflight_only:
        preflight = run_geometry_preflight(
            selection=selection,
            scene_root=args.scene_root.resolve(),
            gpu_index=args.gpu_index,
            sensor_size=args.sensor_size,
            hfov_deg=args.hfov,
        )
        write_json_atomic(output_root / "geometry_preflight.json", preflight)
        print(
            json.dumps(
                {
                    "status": preflight["status"],
                    "episodes": preflight["episode_count"],
                    "invalid_episodes": preflight["invalid_episode_count"],
                    "maximum_metadata_difference_m": preflight[
                        "dataset_initial_dtg_max_absolute_error_m"
                    ],
                }
            )
        )
        if preflight["status"] != "complete":
            raise RuntimeError(
                f"Geometry preflight found {preflight['invalid_episode_count']} "
                "episode(s) unreachable on the installed navmesh"
            )
        return

    shard_paths = sorted(output_root.glob("episode_metrics.shard*.jsonl"))
    if args.aggregate_only:
        records = read_jsonl(shard_paths)
        result = aggregate_records(records, manifest)
        result.update(
            {
                "habitat_sim_version": getattr(habitat_sim, "__version__", "0.3.3"),
                "protocol": {
                    "forward_step_m": 0.25,
                    "turn_angle_deg": 30.0,
                    "success_distance_m": args.success_distance,
                    "distance_to": "VIEW_POINTS",
                    "initial_dtg_source": "runtime_geodesic_to_official_view_points",
                    "max_steps": args.max_steps,
                    "sensor_size": args.sensor_size,
                    "rgb_hfov_deg": args.hfov,
                    "map_updated_every_nav3r_step": True,
                    "ptv3_encoded_every_nav3r_step": True,
                },
                "artifacts": {
                    "selection_manifest": str(manifest_path),
                    "selection_manifest_file_sha256": sha256_file(manifest_path),
                    "episode_jsonl_shards": [str(path) for path in shard_paths],
                    "video_root": str((output_root / "videos").resolve()),
                },
                "provenance": {
                    "evaluator_sha256": sha256_file(Path(__file__).resolve()),
                    "objectnav_online_sha256": sha256_file(
                        args.project_root.resolve()
                        / "nav3r"
                        / "navigation"
                        / "objectnav_online.py"
                    ),
                    "ptv3_worker_sha256": sha256_file(
                        args.project_root.resolve()
                        / "scripts"
                        / "ptv3_objectnav_worker.py"
                    ),
                    "correctnav_policy_sha256": sha256_file(
                        args.project_root.resolve()
                        / "nav3r"
                        / "navigation"
                        / "correctnav_policy.py"
                    ),
                    "correctnav_config_sha256": sha256_if_file(
                        args.project_root.resolve()
                        / "runtime"
                        / "correctnav"
                        / "checkpoints"
                        / "correctnav-ckpt"
                        / "config.json"
                    ),
                    "correctnav_weight_index_sha256": sha256_if_file(
                        args.project_root.resolve()
                        / "runtime"
                        / "correctnav"
                        / "checkpoints"
                        / "correctnav-ckpt"
                        / "model.safetensors.index.json"
                    ),
                    "sonata_source_commit": SONATA_SOURCE_COMMIT,
                    "sonata_checkpoint_expected_sha256": SONATA_CHECKPOINT_SHA256,
                },
            }
        )
        write_json_atomic(output_root / "result.json", result)
        write_flat_csv(
            output_root / "episode_metrics.csv",
            [record for record in records if record.get("status") == "complete"],
        )
        print(json.dumps({"status": result["status"], "aggregate": result["aggregate"]}))
        return

    shard_selection = [
        item
        for index, item in enumerate(selection)
        if index % args.num_shards == args.shard_index
    ]
    shard_jsonl = output_root / f"episode_metrics.shard{args.shard_index}of{args.num_shards}.jsonl"
    existing = read_jsonl([shard_jsonl])
    completed_keys = {
        (record.get("episode_identity_sha256"), record.get("policy"))
        for record in existing
        if record.get("status") == "complete"
    }

    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    correctnav = load_correctnav_policy(args)
    ptv3 = None
    if "nav3r_ptv3_correctnav" in selected_policies(args.policy):
        ptv3 = PTV3Sidecar(
            python=args.ptv3_python,
            worker_script=args.ptv3_worker,
            project_root=args.project_root,
            sonata_root=args.sonata_root,
            sonata_checkpoint=args.sonata_checkpoint,
            expected_sonata_sha256=args.sonata_sha256,
            request_root=output_root
            / "worker_requests"
            / f"shard{args.shard_index}of{args.num_shards}",
        )

    simulator = None
    simulator_scene = None
    content_cache: dict[Path, dict[str, Any]] = {}
    try:
        for selected in shard_selection:
            content_path = Path(selected["content_path"])
            content = content_cache.setdefault(content_path, load_gzip_json(content_path))
            episode = content["episodes"][int(selected["episode_index"])]
            observed_identity = episode_identity(
                split=args.split,
                scene_id=selected["scene_id"],
                episode_index=int(selected["episode_index"]),
                episode=episode,
            )
            if observed_identity != selected["identity_sha256"]:
                raise RuntimeError("Official episode identity changed after selection")
            if simulator is None or simulator_scene != selected["scene_id"]:
                if simulator is not None:
                    simulator.close()
                scene, navmesh = resolve_scene_assets(
                    args.scene_root.resolve(), selected["scene_id"]
                )
                simulator = make_simulator(
                    scene=scene,
                    navmesh=navmesh,
                    gpu_index=args.gpu_index,
                    sensor_size=args.sensor_size,
                    hfov_deg=args.hfov,
                )
                simulator_scene = selected["scene_id"]
            for policy_name in selected_policies(args.policy):
                key = (selected["identity_sha256"], policy_name)
                if key in completed_keys:
                    continue
                try:
                    record = run_episode(
                        sim=simulator,
                        content=content,
                        episode=episode,
                        selection=selected,
                        policy_name=policy_name,
                        correctnav=correctnav,
                        ptv3=ptv3,
                        output_root=output_root,
                        args=args,
                    )
                except Exception as error:
                    record = {
                        "schema": "nav3r-hm3d-objectnav-online-episode/v1",
                        "status": "error",
                        "episode_identity_sha256": selected["identity_sha256"],
                        "scene_id": selected["scene_id"],
                        "episode_id": selected["episode_id"],
                        "object_category": selected["object_category"],
                        "policy": policy_name,
                        "official_goal_coordinates_passed_to_policy": False,
                        "error": f"{type(error).__name__}: {error}",
                    }
                append_jsonl(shard_jsonl, record)
                if record["status"] != "complete":
                    raise RuntimeError(record["error"])
                completed_keys.add(key)
    finally:
        if simulator is not None:
            simulator.close()
        if ptv3 is not None:
            ptv3.close()

    shard_records = read_jsonl([shard_jsonl])
    expected = len(shard_selection) * len(selected_policies(args.policy))
    complete_count = sum(record.get("status") == "complete" for record in shard_records)
    shard_summary = {
        "schema": "nav3r-hm3d-objectnav-online-shard/v1",
        "status": "complete" if complete_count == expected else "incomplete",
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "expected_records": expected,
        "complete_records": complete_count,
        "jsonl": str(shard_jsonl),
        "jsonl_sha256": sha256_file(shard_jsonl),
    }
    write_json_atomic(
        output_root / f"shard{args.shard_index}of{args.num_shards}.summary.json",
        shard_summary,
    )
    print(json.dumps(shard_summary))


if __name__ == "__main__":
    main()
