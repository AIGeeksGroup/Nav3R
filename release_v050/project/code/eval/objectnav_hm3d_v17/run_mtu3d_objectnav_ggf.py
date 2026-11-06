#!/usr/bin/env python3
"""MTU3D official-style GGF executor on HM3D ObjectNav-v2 episodes.

The learned policy receives RGB-D, poses, the official category string, and
goal-independent frontier candidates.  It never receives ObjectNav goal or
view-point coordinates.  Habitat's navmesh and GreedyGeodesicFollower are used
only after MTU3D has selected a world-space object/frontier waypoint.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Iterable, Mapping

import cv2
import habitat_sim
import imageio.v2 as imageio
import numpy as np
from habitat_sim.agent import ActionSpec, ActuationSpec, AgentConfiguration
from habitat_sim.utils.common import quat_from_coeffs
from frontier_utils import (
    convert_meters_to_pixel,
    detect_frontier_waypoints,
    get_polar_angle,
    get_topdown_map_from_sim,
    map_coors_to_pixel,
    pixel_to_map_coors,
    reveal_fog_of_war,
)

from nav3r.navigation.mtu3d_objectnav import (
    OccupancyConfig,
    SensorOccupancyMap,
    depth_clearance,
    fixed_initial_scan_actions,
    frontier_terminal_escape_action,
    model_ranked_frontier_fallback,
    official_objectnav_metrics,
    objectnav_category_prompt,
    recyclable_unvisited_frontiers,
    waypoint_action,
    waypoint_redecision_reason,
)

try:
    from PIL import Image, ImageDraw
except ImportError:  # pragma: no cover
    Image = None
    ImageDraw = None


POLICIES = ("mtu3d_baseline", "nav3r_zplusm_mtu3d")
ACTION_TO_SIM = {
    "MOVE_FORWARD": "move_forward",
    "TURN_LEFT": "turn_left",
    "TURN_RIGHT": "turn_right",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_gzip_json(path: Path) -> dict[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def safe_name(value: str) -> str:
    return "".join(character if character.isalnum() else "-" for character in value)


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
        raise FileNotFoundError(content_root)
    candidates: list[dict[str, Any]] = []
    for content_path in sorted(content_root.glob("*.json.gz")):
        scene_id = content_path.name.removesuffix(".json.gz")
        content = load_gzip_json(content_path)
        for index, episode in enumerate(content.get("episodes", [])):
            category = str(episode.get("object_category", ""))
            if not category:
                continue
            candidates.append(
                {
                    "identity_sha256": episode_identity(
                        split=split,
                        scene_id=scene_id,
                        episode_index=index,
                        episode=episode,
                    ),
                    "scene_id": scene_id,
                    "episode_index": index,
                    "episode_id": str(episode.get("episode_id", index)),
                    "object_category": category,
                    "content_path": str(content_path.resolve()),
                }
            )
    if not candidates:
        raise RuntimeError(f"no episodes found under {content_root}")
    return candidates


def balanced_candidates(
    candidates: list[dict[str, Any]], *, seed: int
) -> list[dict[str, Any]]:
    by_category: dict[str, list[dict[str, Any]]] = {}
    for candidate in candidates:
        by_category.setdefault(candidate["object_category"], []).append(candidate)
    expected = {"chair", "bed", "plant", "toilet", "tv_monitor", "sofa"}
    if set(by_category) != expected:
        raise RuntimeError(f"unexpected ObjectNav categories: {sorted(by_category)}")
    for category, values in by_category.items():
        values.sort(
            key=lambda item: hashlib.sha256(
                f"{seed}|{category}|{item['identity_sha256']}".encode()
            ).hexdigest()
        )
    ordered: list[dict[str, Any]] = []
    for offset in range(max(map(len, by_category.values()))):
        for category in sorted(by_category):
            if offset < len(by_category[category]):
                ordered.append(dict(by_category[category][offset]))
    return ordered


def resolve_scene_assets(scene_root: Path, scene_id: str) -> tuple[Path, Path]:
    directories = sorted((scene_root / "val").glob(f"*-{scene_id}"))
    if len(directories) != 1:
        raise RuntimeError(f"expected one HM3D scene for {scene_id}, found {len(directories)}")
    scene = directories[0] / f"{scene_id}.basis.glb"
    navmesh = directories[0] / f"{scene_id}.basis.navmesh"
    if not scene.is_file() or not navmesh.is_file():
        raise FileNotFoundError(directories[0])
    return scene.resolve(), navmesh.resolve()


def episode_goal_positions(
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
    positions: list[list[float]] = []
    for goal in raw_goals or []:
        viewpoints = goal.get("view_points", [])
        for viewpoint in viewpoints:
            state = viewpoint.get("agent_state", viewpoint)
            if "position" in state:
                positions.append([float(value) for value in state["position"]])
        if not viewpoints and "position" in goal:
            positions.append([float(value) for value in goal["position"]])
    if not positions:
        raise RuntimeError("official episode has no evaluation viewpoints")
    return positions


def geodesic_distance(pathfinder: Any, start: np.ndarray, goals: list[list[float]]) -> float:
    path = habitat_sim.MultiGoalShortestPath()
    path.requested_start = np.asarray(start, dtype=np.float32)
    path.requested_ends = np.asarray(goals, dtype=np.float32)
    return float(path.geodesic_distance) if pathfinder.find_path(path) else float("inf")


def quaternion_matrix(rotation: Any) -> np.ndarray:
    real = float(rotation.real)
    x, y, z = [float(value) for value in rotation.imag]
    norm = math.sqrt(real * real + x * x + y * y + z * z)
    real, x, y, z = real / norm, x / norm, y / norm, z / norm
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * real), 2 * (x * z + y * real)],
            [2 * (x * y + z * real), 1 - 2 * (x * x + z * z), 2 * (y * z - x * real)],
            [2 * (x * z - y * real), 2 * (y * z + x * real), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def sensor_pose(agent_state: Any) -> np.ndarray:
    sensor = agent_state.sensor_states["rgb"]
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = quaternion_matrix(sensor.rotation)
    pose[:3, 3] = np.asarray(sensor.position, dtype=np.float32)
    return pose


def make_simulator(
    *,
    scene: Path,
    navmesh: Path,
    gpu_index: int,
    width: int,
    height: int,
    hfov_deg: float,
    scan_turn_degrees: float = 15.0,
    navigation_turn_degrees: float = 30.0,
    move_forward_step_m: float = 0.25,
) -> habitat_sim.Simulator:
    simulator = habitat_sim.SimulatorConfiguration()
    simulator.scene_id = str(scene)
    simulator.gpu_device_id = int(gpu_index)
    simulator.enable_physics = False
    simulator.allow_sliding = False
    rgb = habitat_sim.CameraSensorSpec()
    rgb.uuid = "rgb"
    rgb.sensor_type = habitat_sim.SensorType.COLOR
    rgb.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    rgb.resolution = [int(height), int(width)]
    rgb.position = [0.0, 1.31, 0.0]
    rgb.hfov = float(hfov_deg)
    depth = habitat_sim.CameraSensorSpec()
    depth.uuid = "depth"
    depth.sensor_type = habitat_sim.SensorType.DEPTH
    depth.sensor_subtype = habitat_sim.SensorSubType.PINHOLE
    depth.resolution = [int(height), int(width)]
    depth.position = [0.0, 1.31, 0.0]
    depth.hfov = float(hfov_deg)
    depth.near = 0.5
    depth.far = 5.0
    depth.normalize_depth = False
    agent = AgentConfiguration()
    agent.height = 1.41
    agent.radius = 0.17
    agent.sensor_specifications = [rgb, depth]
    agent.action_space = {
        "move_forward": ActionSpec(
            "move_forward", ActuationSpec(amount=float(move_forward_step_m))
        ),
        "turn_left": ActionSpec(
            "turn_left", ActuationSpec(amount=float(navigation_turn_degrees))
        ),
        "turn_right": ActionSpec(
            "turn_right", ActuationSpec(amount=float(navigation_turn_degrees))
        ),
    }
    # GGF requires exactly one ActionSpec for each registered control name.
    # The official MTU3D protocol uses the same 30-degree left turn for scan
    # and navigation, so no duplicate scan action is needed in v16.
    if not math.isclose(scan_turn_degrees, navigation_turn_degrees):
        agent.action_space["scan_turn_left"] = ActionSpec(
            "turn_left", ActuationSpec(amount=float(scan_turn_degrees))
        )
    sim = habitat_sim.Simulator(habitat_sim.Configuration(simulator, [agent]))
    if not sim.pathfinder.is_loaded and not sim.pathfinder.load_nav_mesh(str(navmesh)):
        sim.close()
        raise RuntimeError(f"could not load navmesh {navmesh}")
    return sim


def annotate(frame: np.ndarray, lines: list[str]) -> np.ndarray:
    rgb = np.asarray(frame, dtype=np.uint8)[..., :3]
    if Image is None:
        return rgb
    image = Image.fromarray(rgb)
    draw = ImageDraw.Draw(image)
    draw.rectangle((0, 0, image.width, min(image.height, 8 + 14 * len(lines))), fill=(0, 0, 0))
    for index, line in enumerate(lines):
        draw.text((5, 3 + 14 * index), str(line), fill=(255, 255, 255))
    return np.asarray(image)


class MTU3DWorker:
    def __init__(self, args: argparse.Namespace, policy: str, request_root: Path) -> None:
        request_root.mkdir(parents=True, exist_ok=True)
        self.request_root = request_root
        self.counter = 0
        self.stderr_path = request_root / f"{policy}.worker.stderr.log"
        self.stderr = self.stderr_path.open("a", encoding="utf-8")
        environment = dict(os.environ)
        python_paths = [
            str(args.root.resolve()),
            str(args.sonata_source.resolve()),
            str(args.fastsam_source_parent.resolve()),
        ]
        if environment.get("PYTHONPATH"):
            python_paths.append(environment["PYTHONPATH"])
        environment["PYTHONPATH"] = os.pathsep.join(python_paths)
        environment["HF_ENDPOINT"] = args.hf_endpoint
        environment["HF_HOME"] = str(args.hf_home.resolve())
        environment["TORCH_HOME"] = str(args.torch_home.resolve())
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["MTU3D_OFFLINE_CHECKPOINT_INIT"] = "1"
        environment["HF_HUB_OFFLINE"] = "1"
        environment["TRANSFORMERS_OFFLINE"] = "1"
        environment["TOKENIZERS_PARALLELISM"] = "false"
        worker_command = [
                str(args.mtu3d_python.resolve()),
                str(args.worker_script.resolve()),
                "--root", str(args.root.resolve()),
                "--mtu3d-root", str(args.mtu3d_root.resolve()),
                "--stage1-checkpoint", str(args.stage1_checkpoint.resolve()),
                "--stage2-checkpoint", str(args.stage2_checkpoint.resolve()),
                "--sonata-checkpoint", str(args.sonata_checkpoint.resolve()),
                "--adapter", str(args.adapter.resolve()),
                "--fastsam-checkpoint", str(args.fastsam_checkpoint.resolve()),
                "--sonata-source", str(args.sonata_source.resolve()),
                "--fastsam-source-parent", str(args.fastsam_source_parent.resolve()),
                "--zplusm-weights", str(args.zplusm_weights.resolve()),
                "--mvsplat-checkpoint", str(args.mvsplat_checkpoint.resolve()),
                "--mvsplat-config", str(args.mvsplat_config.resolve()),
                "--policy", policy,
                "--reconstruction-window-views",
                str(args.zplusm_reconstruction_window),
                "--sensor-hfov-deg",
                str(args.hfov_deg),
                "--zplusm-stream-mode",
                "window",
            ]
        if args.training_cache_root is not None:
            worker_command.extend(
                ["--training-cache-root", str(args.training_cache_root.resolve())]
            )
        if args.collector_baseline_policy:
            worker_command.append("--collector-baseline-policy")
        self.process = subprocess.Popen(
            worker_command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self.stderr,
            text=True,
            bufsize=1,
            cwd=str(args.root.resolve()),
            env=environment,
        )
        self.ready = self._read("ready")

    def _read(self, expected: str) -> dict[str, Any]:
        if self.process.stdout is None:
            raise RuntimeError("worker stdout missing")
        while True:
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(f"worker exited before {expected}; rc={self.process.poll()}")
            try:
                payload = json.loads(line)
            except json.JSONDecodeError:
                continue
            if payload.get("type") == "error":
                raise RuntimeError(f"worker error: {payload}")
            if payload.get("type") == expected:
                return payload

    def reset(self, identity: str) -> None:
        self._send({"type": "reset", "episode_identity": identity})
        self._read("reset")

    def _send(self, payload: Mapping[str, Any]) -> None:
        if self.process.stdin is None:
            raise RuntimeError("worker stdin missing")
        self.process.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.process.stdin.flush()

    def decide(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        poses: np.ndarray,
        agent_positions: np.ndarray,
        frontiers: np.ndarray,
        category: str,
        category_prompt: str,
        decision_index: int,
        update_geometry: bool = True,
    ) -> dict[str, Any]:
        request_id = f"{os.getpid()}-{self.counter:06d}"
        self.counter += 1
        path = self.request_root / f"{request_id}.npz"
        np.savez_compressed(
            path,
            rgb=rgb,
            depth=depth,
            sensor_pose_c2w=poses,
            agent_position=agent_positions,
        )
        try:
            self._send(
                {
                    "type": "decide",
                    "observation_npz": str(path.resolve()),
                    "frontiers_world": frontiers.astype(float).tolist(),
                    "goal_category": category,
                    "goal_prompt": category_prompt,
                    "decision_index": int(decision_index),
                    "update_geometry": bool(update_geometry),
                }
            )
            return self._read("decision")
        finally:
            path.unlink(missing_ok=True)

    def scan_update(
        self,
        *,
        rgb: np.ndarray,
        depth: np.ndarray,
        poses: np.ndarray,
        agent_positions: np.ndarray,
        scan_index: int,
    ) -> dict[str, Any]:
        """Accumulate target-free RGB-D geometry without invoking navigation."""
        request_id = f"{os.getpid()}-{self.counter:06d}"
        self.counter += 1
        path = self.request_root / f"{request_id}.npz"
        np.savez_compressed(
            path,
            rgb=rgb,
            depth=depth,
            sensor_pose_c2w=poses,
            agent_position=agent_positions,
        )
        try:
            self._send(
                {
                    "type": "scan_update",
                    "observation_npz": str(path.resolve()),
                    "scan_index": int(scan_index),
                }
            )
            return self._read("scan_update")
        finally:
            path.unlink(missing_ok=True)

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self._send({"type": "close"})
                self._read("closed")
        finally:
            if self.process.stdin is not None:
                self.process.stdin.close()
            try:
                self.process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                self.process.wait(timeout=20)
            self.stderr.close()


def run_episode(
    *,
    args: argparse.Namespace,
    selected: Mapping[str, Any],
    policy: str,
    worker: MTU3DWorker,
    video_root: Path,
) -> dict[str, Any]:
    content = load_gzip_json(Path(selected["content_path"]))
    episode = content["episodes"][int(selected["episode_index"])]
    scene, navmesh = resolve_scene_assets(args.scene_root, str(selected["scene_id"]))
    sim = make_simulator(
        scene=scene,
        navmesh=navmesh,
        gpu_index=args.gpu_index,
        width=args.sensor_width,
        height=args.sensor_height,
        hfov_deg=args.hfov_deg,
        scan_turn_degrees=args.initial_scan_turn_degrees,
        navigation_turn_degrees=args.navigation_turn_degrees,
        move_forward_step_m=args.move_forward_step,
    )
    video_path = video_root / f"{policy}_{safe_name(str(selected['episode_id']))}_{str(selected['identity_sha256'])[:10]}.mp4"
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(video_path, fps=args.video_fps, codec="libx264", quality=7)
    try:
        state = habitat_sim.AgentState()
        state.position = np.asarray(episode["start_position"], dtype=np.float32)
        state.rotation = quat_from_coeffs(np.asarray(episode["start_rotation"], dtype=np.float32))
        sim.get_agent(0).set_state(state, reset_sensors=True)
        official_goals = episode_goal_positions(content, episode)
        start_position = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
        snapped_start = np.asarray(sim.pathfinder.snap_point(start_position), dtype=np.float32)
        start_snap_distance = float(np.linalg.norm(snapped_start - start_position))
        goal_snap_distances = [
            float(
                np.linalg.norm(
                    np.asarray(sim.pathfinder.snap_point(np.asarray(goal, dtype=np.float32)))
                    - np.asarray(goal, dtype=np.float32)
                )
            )
            for goal in official_goals
        ]
        if (
            not math.isfinite(start_snap_distance)
            or start_snap_distance > args.maximum_navmesh_snap_m
        ):
            raise RuntimeError(
                f"official start/navmesh mismatch: {start_snap_distance:.6f} m"
            )
        # Habitat challenge-2023 evaluates DistanceToGoal against every
        # official ObjectNav view point.  Snap distances are provenance only;
        # filtering them changes the benchmark goal set and is not permitted.
        goals = official_goals
        finite_goal_snap_distances = [
            distance for distance in goal_snap_distances if math.isfinite(distance)
        ]
        navmesh_aligned_goal_count = sum(
            int(math.isfinite(distance) and distance <= args.maximum_navmesh_snap_m)
            for distance in goal_snap_distances
        )
        initial_dtg = geodesic_distance(sim.pathfinder, start_position, goals)
        if not math.isfinite(initial_dtg):
            raise RuntimeError("official episode is unreachable from its start")
        worker.reset(str(selected["identity_sha256"]))
        mapper = SensorOccupancyMap(
            OccupancyConfig(
                resolution_m=0.20,
                ray_stride_px=12,
                maximum_frontiers=12,
            )
        )
        observations = sim.get_sensor_observations()
        history_rgb: list[np.ndarray] = []
        history_depth: list[np.ndarray] = []
        history_pose: list[np.ndarray] = []
        history_agent_position: list[np.ndarray] = []
        visited_frontiers: list[np.ndarray] = []
        target_world = None
        target_is_object = False
        committed_control_target: np.ndarray | None = None
        target_decision = None
        decision_trace: list[dict[str, Any]] = []
        action_trace: list[dict[str, Any]] = []
        path_length = 0.0
        collision_count = 0
        forward_count = 0
        stop_called = False
        category_prompt = objectnav_category_prompt(str(episode["object_category"]))
        actions_since_decision = 0
        waypoint_collisions = 0
        nonprogress_actions = 0
        alternating_turn_actions = 0
        frontier_terminal_turns = 0
        last_control_action: str | None = None
        last_action_collision = False
        pending_object_validation = False
        forced_redecision_reason: str | None = None
        object_confirmation_count = 0
        last_object_confirmation_target: np.ndarray | None = None
        started = time.perf_counter()
        scan_actions = fixed_initial_scan_actions(args.initial_scan_turns)
        for scan_step, action in enumerate(scan_actions):
            rgb = np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth"], dtype=np.float32).squeeze()
            agent_state = sim.get_agent(0).get_state()
            pose = sensor_pose(agent_state)
            agent_position = np.asarray(agent_state.position, dtype=np.float32)
            mapper.update(
                depth,
                pose,
                hfov_deg=args.hfov_deg,
                agent_floor_y=float(agent_position[1]),
            )
            history_rgb.append(rgb.copy())
            history_depth.append(depth.copy())
            history_pose.append(pose.copy())
            history_agent_position.append(agent_position.copy())
            scan_update = None
            if (
                policy == "nav3r_zplusm_mtu3d"
                and len(history_rgb) >= args.zplusm_reconstruction_window
            ):
                scan_update = worker.scan_update(
                    rgb=np.stack(history_rgb),
                    depth=np.stack(history_depth),
                    poses=np.stack(history_pose),
                    agent_positions=np.stack(history_agent_position),
                    scan_index=scan_step,
                )
            writer.append_data(
                annotate(
                    rgb,
                    [
                        f"{policy} | step={scan_step} | initial RGB-D scan",
                        "action=TURN_LEFT | fixed protocol action",
                        "goal category/coordinates not used",
                        f"scan={scan_step + 1}/{args.initial_scan_turns} | turn={args.initial_scan_turn_degrees:g} deg",
                        f"target-free zplusm update={'yes' if scan_update else 'not applicable/warm-up'}",
                        f"action counted in max_steps={args.max_steps}",
                    ],
                )
            )
            previous = agent_position.copy()
            observations = sim.step("scan_turn_left")
            current = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            displacement = float(np.linalg.norm(current - previous))
            if (
                not math.isfinite(displacement)
                or displacement > args.maximum_navmesh_snap_m
            ):
                raise RuntimeError(
                    "initial scan changed agent position: "
                    f"step={scan_step}, displacement={displacement:.6f} m"
                )
            path_length += displacement
            action_trace.append(
                {
                    "step": scan_step,
                    "phase": "initial_scan",
                    "action": action,
                    "collision": False,
                    "displacement_m": displacement,
                    "goal_category_used": False,
                    "goal_coordinates_used": False,
                    "fixed_protocol_action": True,
                    "rgbd_observation_recorded": True,
                    "point_cloud_update_requested": scan_update is not None,
                    "scan_update": scan_update,
                }
            )
        if len(history_rgb) != args.initial_scan_turns:
            raise RuntimeError("initial RGB-D scan history was truncated")
        first_navigation_iteration = True
        for step in range(args.initial_scan_turns, args.max_steps):
            rgb = np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth"], dtype=np.float32).squeeze()
            agent_state = sim.get_agent(0).get_state()
            pose = sensor_pose(agent_state)
            agent_position = np.asarray(agent_state.position, dtype=np.float32)
            map_update = mapper.update(
                depth,
                pose,
                hfov_deg=args.hfov_deg,
                agent_floor_y=float(agent_position[1]),
            )
            # The 24th scan action returns to the initial heading.  Do not add
            # that duplicate pose before the first target-aware decision: both
            # arms must consume exactly the same 24 target-free scan views.
            if not (first_navigation_iteration and args.initial_scan_turns):
                history_rgb.append(rgb.copy())
                history_depth.append(depth.copy())
                history_pose.append(pose.copy())
                history_agent_position.append(agent_position.copy())
                history_rgb = history_rgb[-args.observation_window :]
                history_depth = history_depth[-args.observation_window :]
                history_pose = history_pose[-args.observation_window :]
                history_agent_position = history_agent_position[-args.observation_window :]

            # Preserve the stated online protocol after replacing per-action
            # model re-decision: every Nav3R navigation observation still
            # updates the target-independent cumulative ZPlusM point cloud.
            navigation_point_update = None
            if (
                policy == "nav3r_zplusm_mtu3d"
                and not first_navigation_iteration
                and len(history_rgb) >= args.zplusm_reconstruction_window
            ):
                navigation_point_update = worker.scan_update(
                    rgb=np.stack(history_rgb),
                    depth=np.stack(history_depth),
                    poses=np.stack(history_pose),
                    agent_positions=np.stack(history_agent_position),
                    scan_index=step,
                )

            if forced_redecision_reason is not None:
                redecision_reason = forced_redecision_reason
                forced_redecision_reason = None
                target_distance_before = float("inf")
            elif last_action_collision:
                # Give the sensor-only recovery controller one turn before
                # abandoning the semantic waypoint.  Otherwise a single
                # contact immediately selects the same blocked frontier.
                redecision_reason = None
                target_distance_before = float(
                    np.linalg.norm(
                        np.asarray(target_world, dtype=np.float32)[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
            elif pending_object_validation:
                redecision_reason = "object_waypoint_validation"
                target_distance_before = float(
                    np.linalg.norm(
                        np.asarray(target_world, dtype=np.float32)[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
            elif target_world is None:
                redecision_reason = "initial_navigation_decision"
                target_distance_before = float("inf")
            else:
                target_distance_before = float(
                    np.linalg.norm(
                        np.asarray(target_world, dtype=np.float32)[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
                # Reaching a committed object is handled by STOP below and
                # takes precedence over an action/stall budget expiry.
                if target_is_object and target_distance_before <= args.object_stop_distance:
                    redecision_reason = None
                else:
                    redecision_reason = waypoint_redecision_reason(
                        has_target=True,
                        is_object_target=target_is_object,
                        target_distance_m=target_distance_before,
                        actions_since_decision=actions_since_decision,
                        consecutive_collisions=waypoint_collisions,
                        nonprogress_actions=nonprogress_actions,
                        alternating_turn_actions=alternating_turn_actions,
                        frontier_reached_distance_m=args.frontier_reached_distance,
                        maximum_waypoint_actions=args.maximum_waypoint_actions,
                        maximum_consecutive_collisions=args.maximum_waypoint_collisions,
                        maximum_nonprogress_actions=args.maximum_nonprogress_actions,
                        maximum_alternating_turn_actions=args.maximum_alternating_turn_actions,
                    )
            if redecision_reason is not None:
                recover_from_failed_object = bool(
                    target_is_object
                    and redecision_reason
                    in {
                        "repeated_collision",
                        "no_progress",
                        "alternating_turns",
                        "waypoint_action_budget",
                    }
                )
                raw_frontiers = mapper.frontiers(agent_position, pose)
                frontier_filter = recyclable_unvisited_frontiers(
                    raw_frontiers,
                    visited_frontiers,
                    visited_radius_m=args.visited_frontier_radius,
                )
                frontiers = np.asarray(
                    frontier_filter["frontiers_world"], dtype=np.float32
                ).reshape(-1, 3)
                frontier_memory_reset = bool(frontier_filter["memory_reset"])
                if frontier_memory_reset:
                    visited_frontiers.clear()
                decision_started = time.perf_counter()
                target_decision = worker.decide(
                    rgb=np.stack(history_rgb),
                    depth=np.stack(history_depth),
                    poses=np.stack(history_pose),
                    agent_positions=np.stack(history_agent_position),
                    frontiers=frontiers,
                    category=str(episode["object_category"]),
                    category_prompt=category_prompt,
                    decision_index=len(decision_trace),
                    update_geometry=False,
                )
                raw_target_world = np.asarray(
                    target_decision["target_world"], dtype=np.float32
                )
                raw_target_is_object = bool(target_decision["is_object_target"])
                target_world = raw_target_world.copy()
                target_is_object = raw_target_is_object
                failed_object_recovery = bool(
                    raw_target_is_object and recover_from_failed_object
                )
                recovery_frontier = None
                if failed_object_recovery:
                    recovery_frontier = model_ranked_frontier_fallback(
                        frontiers, target_decision["details"]
                    )
                    if recovery_frontier is not None:
                        target_world = np.asarray(
                            recovery_frontier["target_world"], dtype=np.float32
                        )
                        target_is_object = False
                if target_is_object:
                    if (
                        last_object_confirmation_target is not None
                        and float(
                            np.linalg.norm(
                                target_world[[0, 2]]
                                - last_object_confirmation_target[[0, 2]]
                            )
                        )
                        <= args.object_confirmation_radius
                    ):
                        object_confirmation_count += 1
                    else:
                        object_confirmation_count = 1
                    last_object_confirmation_target = target_world.copy()
                else:
                    object_confirmation_count = 0
                    last_object_confirmation_target = None
                    if not visited_frontiers or min(
                        float(
                            np.linalg.norm(
                                target_world[[0, 2]] - visited[[0, 2]]
                            )
                        )
                        for visited in visited_frontiers
                    ) > args.visited_frontier_radius:
                        visited_frontiers.append(target_world.copy())
                pending_object_validation = False
                decision_trace.append(
                    {
                        "step": step,
                        "phase": "navigation",
                        "decision_reason": redecision_reason,
                        "observation_window_views": len(history_rgb),
                        "initial_scan_views_used": (
                            len(history_rgb) if not decision_trace else 0
                        ),
                        "raw_frontier_count": int(len(raw_frontiers)),
                        "unvisited_frontier_count": int(len(frontiers)),
                        "frontier_memory_reset": frontier_memory_reset,
                        "visited_frontier_count": int(len(visited_frontiers)),
                        "official_goal_category": str(episode["object_category"]),
                        "goal_prompt": category_prompt,
                        "target_world": target_world.astype(float).tolist(),
                        "is_object_target": target_is_object,
                        "raw_model_target_world": raw_target_world.astype(float).tolist(),
                        "raw_model_is_object_target": raw_target_is_object,
                        "failed_object_recovery_requested": failed_object_recovery,
                        "model_ranked_frontier_fallback": (
                            None
                            if recovery_frontier is None
                            else {
                                "frontier_index": int(
                                    recovery_frontier["frontier_index"]
                                ),
                                "ground_logit": float(
                                    recovery_frontier["ground_logit"]
                                ),
                                "uses_goal_coordinates": False,
                                "uses_navmesh": False,
                            }
                        ),
                        "object_confirmation_count": object_confirmation_count,
                        "details": target_decision["details"],
                        "zplusm_runtime": target_decision.get("zplusm_runtime"),
                        "zplusm_error": target_decision.get("zplusm_error"),
                        "worker_seconds": target_decision.get("worker_seconds"),
                        "roundtrip_seconds": float(time.perf_counter() - decision_started),
                    }
                )
                actions_since_decision = 0
                waypoint_collisions = 0
                nonprogress_actions = 0
                alternating_turn_actions = 0
                last_control_action = None
                last_action_collision = False
                committed_control_target = None
                if first_navigation_iteration:
                    # MTU3D has now merged all scan views into its persistent
                    # native 3D representation.  Keep only the post-scan live
                    # view for later incremental decisions.
                    history_rgb = [rgb.copy()]
                    history_depth = [depth.copy()]
                    history_pose = [pose.copy()]
                    history_agent_position = [agent_position.copy()]

            planner = mapper.navigation_subgoal(
                agent_position,
                np.asarray(target_world, dtype=np.float32),
                lookahead_m=args.planner_lookahead,
                obstacle_inflation_cells=args.planner_obstacle_inflation_cells,
                maximum_target_snap_m=args.maximum_object_target_snap,
            )
            candidate_control_target = np.asarray(
                planner["subgoal_world"], dtype=np.float32
            )
            committed_control_distance = (
                float("inf")
                if committed_control_target is None
                else float(
                    np.linalg.norm(
                        committed_control_target[[0, 2]]
                        - agent_position[[0, 2]]
                    )
                )
            )
            planner_subgoal_replanned = bool(
                committed_control_target is None
                or committed_control_distance
                <= args.planner_subgoal_reached_distance
                or last_action_collision
                or str(planner["status"]).startswith("rotate_in_place")
            )
            if planner_subgoal_replanned:
                committed_control_target = candidate_control_target.copy()
            control_target = np.asarray(
                committed_control_target, dtype=np.float32
            )
            terminal_target = np.asarray(planner["terminal_world"], dtype=np.float32)
            target_distance = float(
                np.linalg.norm(target_world[[0, 2]] - agent_position[[0, 2]])
            )
            terminal_distance = float(
                np.linalg.norm(terminal_target[[0, 2]] - agent_position[[0, 2]])
            )
            object_reached_reason = None
            if target_is_object and target_distance <= args.object_stop_distance:
                object_reached_reason = "model_object_waypoint_distance"
            elif (
                target_is_object
                and planner["status"] == "observed_free_astar"
                and terminal_distance <= args.object_terminal_stop_distance
                and float(planner["target_snap_m"]) <= args.maximum_object_target_snap
            ):
                object_reached_reason = "observed_free_terminal_reached"
            local = waypoint_action(
                agent_position=agent_position,
                agent_rotation_matrix=quaternion_matrix(agent_state.rotation),
                target_world=control_target,
                depth_m=depth,
                # STOP is handled explicitly against the committed raw/terminal
                # object waypoint above; intermediate A* subgoals never stop.
                is_object_target=False,
                object_stop_distance_m=args.object_stop_distance,
                turn_threshold_deg=args.turn_threshold_deg,
                forward_clearance_m=args.forward_clearance,
            )
            action = "STOP" if object_reached_reason else str(local["action"])
            object_validation_turn = False
            collision_recovery_turn = False
            frontier_terminal_escape_forward = False
            frontier_terminal_turns_before = int(frontier_terminal_turns)
            frontier_terminal_reached = bool(
                not target_is_object
                and terminal_distance <= args.planner_subgoal_reached_distance
            )
            if (
                object_reached_reason
                and object_confirmation_count < args.object_confirmations_required
            ):
                # One new target-aware observation is required before STOP.
                # This uses no simulator semantic label or goal coordinate.
                action = "TURN_LEFT"
                object_validation_turn = True
                pending_object_validation = True
                object_reached_reason = None
            elif action != "STOP" and last_action_collision:
                clearance = depth_clearance(depth)
                action = (
                    "TURN_LEFT"
                    if clearance["left"] >= clearance["right"]
                    else "TURN_RIGHT"
                )
                collision_recovery_turn = True
            elif frontier_terminal_reached:
                # Scan a bounded number of headings at a zero-length partial
                # endpoint, then advance only when the live depth image says
                # the center corridor is clear.  This expands the RGB-D map
                # without navmesh access and prevents decision/turn storms.
                frontier_escape = frontier_terminal_escape_action(
                    depth,
                    terminal_turns=frontier_terminal_turns_before,
                    maximum_terminal_turns=args.maximum_frontier_terminal_turns,
                    forward_clearance_m=args.forward_clearance,
                )
                action = str(frontier_escape["action"])
                frontier_terminal_escape_forward = bool(
                    frontier_escape["escape_forward"]
                )
            # A turn may simultaneously finish a frontier, validate an object,
            # and recover from the preceding failed forward action.  Preserve
            # every applicable reason instead of letting branch order erase
            # collision-recovery provenance from the audit trace.
            if last_action_collision and action in ("TURN_LEFT", "TURN_RIGHT"):
                collision_recovery_turn = True
            dtg_before = geodesic_distance(sim.pathfinder, agent_position, goals)
            planner_record = {
                "planner_status": str(planner["status"]),
                "planner_uses_navmesh": bool(planner["uses_navmesh"]),
                "planner_path_cell_count": int(planner["path_cell_count"]),
                "planner_path_length_m": float(planner["path_length_m"]),
                "planner_target_snap_m": float(planner["target_snap_m"]),
                "planner_candidate_subgoal_world": (
                    candidate_control_target.astype(float).tolist()
                ),
                "planner_subgoal_world": control_target.astype(float).tolist(),
                "planner_terminal_world": terminal_target.astype(float).tolist(),
                "planner_subgoal_replanned": planner_subgoal_replanned,
            }
            writer.append_data(
                annotate(
                    rgb,
                    [
                        f"{policy} | step={step} decision={len(decision_trace)}",
                        f"goal={episode['object_category']} ({category_prompt}) | action={action}",
                        f"candidate={'object' if target_is_object else 'frontier'} | raw={target_distance:.2f}m terminal={terminal_distance:.2f}m",
                        f"commit_age={actions_since_decision} | planner={planner['status']}",
                        f"DTG(evaluator only)={dtg_before:.2f}m | collisions={collision_count}",
                        "policy inputs: RGB-D + category + egomotion; no goal coordinates/navmesh",
                    ],
                )
            )
            if action == "STOP":
                stop_called = True
                action_trace.append(
                    {
                        "step": step,
                        "phase": "navigation",
                        "action": action,
                        "collision": False,
                        "object_reached_reason": object_reached_reason,
                        "object_confirmation_count": object_confirmation_count,
                        "collision_recovery_turn": collision_recovery_turn,
                        "frontier_terminal_reached": frontier_terminal_reached,
                        "frontier_terminal_turns_before": (
                            frontier_terminal_turns_before
                        ),
                        "frontier_terminal_escape_forward": (
                            frontier_terminal_escape_forward
                        ),
                        "target_distance_m": target_distance,
                        "terminal_distance_m": terminal_distance,
                        "evaluation_only_dtg_m": dtg_before,
                        "navigation_point_update": navigation_point_update,
                        "map_update": map_update,
                        **planner_record,
                    }
                )
                break
            previous = agent_position.copy()
            observations = sim.step(ACTION_TO_SIM[action])
            current = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
            displacement = float(np.linalg.norm(current - previous))
            path_length += displacement
            displacement_collision = bool(
                action == "MOVE_FORWARD"
                and displacement < args.minimum_forward_displacement
            )
            simulator_collision = bool(observations.get("collided", False))
            collision = bool(action == "MOVE_FORWARD" and simulator_collision)
            collision_map_update = None
            if collision:
                collision_map_update = mapper.mark_collision(
                    previous,
                    quaternion_matrix(agent_state.rotation),
                    attempted_forward_distance_m=args.move_forward_step,
                )
            if action == "MOVE_FORWARD":
                forward_count += 1
                collision_count += int(collision)
            actions_since_decision += 1
            if action == "MOVE_FORWARD":
                waypoint_collisions = (
                    waypoint_collisions + 1 if collision else 0
                )
            if displacement > 0.05:
                nonprogress_actions = 0
            else:
                nonprogress_actions += 1
            if frontier_terminal_reached and action in ("TURN_LEFT", "TURN_RIGHT"):
                frontier_terminal_turns += 1
            else:
                frontier_terminal_turns = 0
            if (
                last_control_action in ("TURN_LEFT", "TURN_RIGHT")
                and action in ("TURN_LEFT", "TURN_RIGHT")
                and last_control_action != action
            ):
                alternating_turn_actions += 1
            elif action not in ("TURN_LEFT", "TURN_RIGHT"):
                alternating_turn_actions = 0
            else:
                alternating_turn_actions = max(0, alternating_turn_actions - 1)
            last_control_action = action
            last_action_collision = collision
            action_trace.append(
                {
                    "step": step,
                    "phase": "navigation",
                    "action": action,
                    "collision": collision,
                    "simulator_collision_observation": simulator_collision,
                    "displacement_collision_diagnostic": displacement_collision,
                    "object_validation_turn": object_validation_turn,
                    "collision_recovery_turn": collision_recovery_turn,
                    "frontier_terminal_reached": frontier_terminal_reached,
                    "frontier_terminal_turns_before": (
                        frontier_terminal_turns_before
                    ),
                    "frontier_terminal_escape_forward": (
                        frontier_terminal_escape_forward
                    ),
                    "collision_map_update": collision_map_update,
                    "object_confirmation_count": object_confirmation_count,
                    "displacement_m": displacement,
                    "target_distance_m": target_distance,
                    "terminal_distance_m": terminal_distance,
                    "bearing_deg": float(local["bearing_deg"]),
                    "clearance_m": local.get("clearance_m"),
                    "actions_since_decision": actions_since_decision,
                    "waypoint_collisions": waypoint_collisions,
                    "nonprogress_actions": nonprogress_actions,
                    "alternating_turn_actions": alternating_turn_actions,
                    "evaluation_only_dtg_m": dtg_before,
                    "navigation_point_update": navigation_point_update,
                    "map_update": map_update,
                    **planner_record,
                }
            )
            if frontier_terminal_reached:
                target_world = None
                committed_control_target = None
                forced_redecision_reason = "frontier_terminal_reached"
            if (step + 1) % 50 == 0:
                print(
                    json.dumps(
                        {
                            "type": "episode_progress",
                            "episode_index": int(selected["episode_index"]),
                            "policy": policy,
                            "steps": step + 1,
                            "decisions": len(decision_trace),
                            "collisions": collision_count,
                            "last_action": action,
                            "planner_status": str(planner["status"]),
                            "free_cells": int(map_update["free_cells"]),
                            "occupied_cells": int(map_update["occupied_cells"]),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            first_navigation_iteration = False
        final_position = np.asarray(sim.get_agent(0).get_state().position, dtype=np.float32)
        final_dtg = geodesic_distance(sim.pathfinder, final_position, goals)
        metrics = official_objectnav_metrics(
            initial_dtg_m=initial_dtg,
            final_dtg_m=final_dtg,
            path_length_m=path_length,
            stop_called=stop_called,
            success_distance_m=args.success_distance,
        )
        return {
            "schema": "nav3r-hm3d-objectnav-mtu3d-ab/v14-empty-rgbd-memory",
            "status": "complete",
            "policy": policy,
            "identity_sha256": selected["identity_sha256"],
            "scene_id": selected["scene_id"],
            "episode_id": selected["episode_id"],
            "episode_index": selected["episode_index"],
            "object_category": selected["object_category"],
            "mtu3d_goal_prompt_source": (
                "official_episode_object_category_verbatim"
            ),
            "mtu3d_intrinsic_aspect_convention": "height_over_width",
            "occupancy_depth_unprojection": (
                "habitat_pinhole_z_depth_no_ray_normalization"
            ),
            "failed_object_waypoint_recovery": (
                "model_ranked_sensor_frontier_after_stall"
            ),
            "failed_object_recovery_uses_goal_coordinates": False,
            "failed_object_recovery_uses_navmesh": False,
            "frontier_memory_exhaustion_recovery": (
                "recycle_sensor_frontier_pool"
            ),
            "frontier_terminal_escape": "bounded_depth_scan_then_clear_forward",
            "empty_stage1_rgbd_handling": (
                "reuse_accumulated_object_memory_and_current_sensor_frontiers"
            ),
            "maximum_frontier_terminal_turns": int(
                args.maximum_frontier_terminal_turns
            ),
            "success": metrics["success"],
            "spl": metrics["spl"],
            "soft_spl": metrics["soft_spl"],
            "initial_dtg_m": initial_dtg,
            "official_start_navmesh_snap_distance_m": start_snap_distance,
            "official_goal_viewpoint_count": len(official_goals),
            "navmesh_aligned_official_goal_viewpoint_count": navmesh_aligned_goal_count,
            "official_goal_navmesh_snap_distance_min_m": min(
                finite_goal_snap_distances
            ),
            "official_goal_navmesh_snap_distance_max_m": max(
                finite_goal_snap_distances
            ),
            "evaluation_uses_all_official_goal_viewpoints": True,
            "evaluation_uses_only_navmesh_aligned_official_goal_viewpoints": False,
            "evaluator_reference": (
                "facebookresearch/habitat-lab challenge-2023 "
                "task/objectnav.yaml + tasks/nav/nav.py"
            ),
            "distance_to": "VIEW_POINTS",
            "success_distance_m": float(args.success_distance),
            "final_dtg_m": final_dtg,
            "path_length_m": path_length,
            "stop_called": stop_called,
            "steps": len(action_trace),
            "decision_count": len(decision_trace),
            "decision_interval_steps": None,
            "waypoint_commitment_enabled": True,
            "maximum_waypoint_actions": int(args.maximum_waypoint_actions),
            "object_confirmations_required": int(
                args.object_confirmations_required
            ),
            "object_confirmation_radius_m": float(
                args.object_confirmation_radius
            ),
            "planner_subgoal_reached_distance_m": float(
                args.planner_subgoal_reached_distance
            ),
            "planner_obstacle_inflation_cells": int(
                args.planner_obstacle_inflation_cells
            ),
            "initial_scan_steps": int(args.initial_scan_turns),
            "initial_scan_action": "TURN_LEFT",
            "initial_scan_turn_degrees": float(args.initial_scan_turn_degrees),
            "initial_scan_full_rotation_degrees": (
                float(args.initial_scan_turn_degrees) * int(args.initial_scan_turns)
            ),
            "navigation_turn_degrees": float(args.navigation_turn_degrees),
            "turn_threshold_degrees": float(args.turn_threshold_deg),
            "move_forward_step_m": float(args.move_forward_step),
            "sensor_resolution": [int(args.sensor_height), int(args.sensor_width)],
            "sensor_hfov_degrees": float(args.hfov_deg),
            "sensor_height_m": 1.31,
            "depth_range_m": [0.5, 5.0],
            "agent_height_m": 1.41,
            "agent_radius_m": 0.17,
            "allow_sliding": False,
            "mtu3d_stage2_coordinate_frame": worker.ready.get(
                "stage2_coordinate_frame"
            ),
            "mtu3d_stage2_checkpoint_sha256": (
                worker.ready.get("hashes") or {}
            ).get("mtu3d_stage2"),
            "mtu3d_stage2_checkpoint_report": worker.ready.get(
                "checkpoint_report"
            ),
            "minimum_forward_displacement_m": float(
                args.minimum_forward_displacement
            ),
            "collision_feedback_updates_occupancy": True,
            "collision_source": "habitat_sim.step_observations.collided",
            "initial_scan_uses_goal_category": False,
            "initial_scan_uses_goal_coordinates": False,
            "initial_scan_consumes_step_budget": True,
            "initial_scan_collects_multiview_rgbd": True,
            "initial_scan_builds_cumulative_point_cloud": True,
            "initial_scan_builds_native_mtu3d_3d_representation": True,
            "initial_scan_native_mtu3d_views": int(args.initial_scan_turns),
            "initial_scan_builds_zplusm_point_cloud": (
                policy == "nav3r_zplusm_mtu3d"
            ),
            "initial_scan_geometry_update_requests": max(
                0, int(args.initial_scan_turns - args.zplusm_reconstruction_window + 1)
            ) if policy == "nav3r_zplusm_mtu3d" else 0,
            "initial_scan_successful_point_updates": sum(
                int(
                    action.get("scan_update") is not None
                    and bool(action["scan_update"].get("point_branch_active"))
                    and bool(
                        (action["scan_update"].get("zplusm_runtime") or {}).get(
                            "zplusm_update_accepted", True
                        )
                    )
                )
                for action in action_trace[: args.initial_scan_turns]
            ),
            "initial_scan_rejected_point_updates": sum(
                int(
                    action.get("scan_update") is not None
                    and not bool(
                        (action["scan_update"].get("zplusm_runtime") or {}).get(
                            "zplusm_update_accepted", True
                        )
                    )
                )
                for action in action_trace[: args.initial_scan_turns]
            ),
            "zplusm_reconstruction_window_views": int(
                args.zplusm_reconstruction_window
            ),
            "navigation_step_budget": int(args.max_steps - args.initial_scan_turns),
            "online_redecision_every_primitive_step": False,
            "online_redecision_every_post_scan_primitive_step": False,
            "navigation_geometry_update_requests": sum(
                int(action.get("navigation_point_update") is not None)
                for action in action_trace[args.initial_scan_turns :]
            ),
            "navigation_successful_point_updates": sum(
                int(
                    action.get("navigation_point_update") is not None
                    and bool(action["navigation_point_update"].get("point_branch_active"))
                    and bool(
                        (action["navigation_point_update"].get("zplusm_runtime") or {}).get(
                            "zplusm_update_accepted", True
                        )
                    )
                )
                for action in action_trace[args.initial_scan_turns :]
            ),
            "collisions": collision_count,
            "forward_actions": forward_count,
            "collision_per_action_rate": collision_count / max(len(action_trace), 1),
            "collision_per_forward_rate": collision_count / max(forward_count, 1),
            "runtime_seconds": float(time.perf_counter() - started),
            "video": str(video_path.resolve()),
            "official_goal_coordinates_passed_to_policy": False,
            "oracle_shortest_path_controller_used": False,
            "frontier_source": "online_rgbd_free_unknown_boundary",
            "low_level_controller": (
                "online_rgbd_occupancy_astar_committed_subgoal_depth_clearance_"
                "collision_feedback"
            ),
            "decision_trace": decision_trace,
            "action_trace": action_trace,
        }
    finally:
        writer.close()
        sim.close()


def training_teacher_label(
    *,
    pathfinder: Any,
    agent_position: np.ndarray,
    official_goals: list[list[float]],
    details: Mapping[str, Any],
    object_distance_m: float,
) -> dict[str, Any]:
    """Label the current candidates without feeding goal geometry to policy.

    This helper is called only after the worker has completed its decision.
    Official goal view points act as privileged supervision only on the
    explicitly authorized training/development split.  They are never written
    into the point-cache artifact or used to alter the rollout action selected
    by frozen MTU3D.
    """
    candidates = np.asarray(
        details.get("candidate_locs_habitat_world_xyz"), dtype=np.float32
    ).reshape(-1, 3)
    object_mask = np.asarray(
        details.get("candidate_real_object_mask"), dtype=bool
    ).reshape(-1)
    if len(candidates) == 0 or len(candidates) != len(object_mask):
        raise RuntimeError("collector did not expose a valid stage-2 candidate set")
    island_index = pathfinder.get_island(np.asarray(agent_position, dtype=np.float32))
    candidate_dtg = []
    candidate_snap = []
    for candidate in candidates:
        snapped = np.asarray(
            pathfinder.snap_point(point=candidate, island_index=island_index),
            dtype=np.float32,
        )
        snap_distance = float(np.linalg.norm(snapped - candidate))
        candidate_snap.append(snap_distance)
        candidate_dtg.append(
            geodesic_distance(pathfinder, snapped, official_goals)
            if np.isfinite(snapped).all()
            else float("inf")
        )
    distances = np.asarray(candidate_dtg, dtype=np.float64)
    finite = np.isfinite(distances)
    eligible_objects = np.flatnonzero(
        object_mask & finite & (distances <= float(object_distance_m))
    )
    finite_frontiers = np.flatnonzero((~object_mask) & finite)
    finite_objects = np.flatnonzero(object_mask & finite)
    if len(eligible_objects):
        pool = eligible_objects
        rule = "object_within_fixed_goal_viewpoint_distance"
    elif len(finite_frontiers):
        pool = finite_frontiers
        rule = "frontier_minimum_geodesic_distance_to_goal_viewpoints"
    elif len(finite_objects):
        pool = finite_objects
        rule = "fallback_object_when_no_reachable_frontier"
    else:
        raise RuntimeError(
            "no development candidate can reach an official goal viewpoint"
        )
    target_index = int(pool[np.argmin(distances[pool])])
    return {
        "schema": "nav3r-objectnav-training-teacher/v20",
        "target_candidate_index": target_index,
        "decision_label": int(object_mask[target_index]),
        "target_kind": "object" if object_mask[target_index] else "frontier",
        "teacher_rule": rule,
        "object_distance_threshold_m": float(object_distance_m),
        "target_geodesic_distance_m": float(distances[target_index]),
        "target_snap_distance_m": float(candidate_snap[target_index]),
        "candidate_count": int(len(candidates)),
        "object_candidate_count": int(object_mask.sum()),
        "frontier_candidate_count": int((~object_mask).sum()),
        "goal_coordinates_passed_to_policy": False,
        "computed_after_policy_decision": True,
        "used_to_control_rollout": False,
    }


def run_episode_ggf(
    *,
    args: argparse.Namespace,
    selected: Mapping[str, Any],
    policy: str,
    worker: MTU3DWorker,
    video_root: Path,
) -> dict[str, Any]:
    """Run one episode with the official MTU3D high/low-level interface.

    Ground-truth ObjectNav view points are used only for the start/final metric
    calls below.  The follower receives only ``snap(model_waypoint)``.
    """

    content = load_gzip_json(Path(selected["content_path"]))
    episode = content["episodes"][int(selected["episode_index"])]
    scene, navmesh = resolve_scene_assets(args.scene_root, str(selected["scene_id"]))
    sim = make_simulator(
        scene=scene,
        navmesh=navmesh,
        gpu_index=args.gpu_index,
        width=args.sensor_width,
        height=args.sensor_height,
        hfov_deg=args.hfov_deg,
        scan_turn_degrees=args.initial_scan_turn_degrees,
        navigation_turn_degrees=args.navigation_turn_degrees,
        move_forward_step_m=args.move_forward_step,
    )
    video_path = video_root / (
        f"{policy}_{safe_name(str(selected['episode_id']))}_"
        f"{str(selected['identity_sha256'])[:10]}.mp4"
    )
    video_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        video_path, fps=args.video_fps, codec="libx264", quality=7
    )
    try:
        state = habitat_sim.AgentState()
        state.position = np.asarray(episode["start_position"], dtype=np.float32)
        state.rotation = quat_from_coeffs(
            np.asarray(episode["start_rotation"], dtype=np.float32)
        )
        sim.get_agent(0).set_state(state, reset_sensors=True)
        agent = sim.get_agent(0)
        pathfinder = sim.pathfinder

        # Evaluator-only values.  Nothing derived from this list is used by
        # scan/frontier/model/follower/STOP control below.
        official_goals = episode_goal_positions(content, episode)
        start_position = np.asarray(agent.get_state().position, dtype=np.float32)
        snapped_start = np.asarray(pathfinder.snap_point(start_position), dtype=np.float32)
        start_snap_distance = float(np.linalg.norm(snapped_start - start_position))
        if (
            not math.isfinite(start_snap_distance)
            or start_snap_distance > args.maximum_navmesh_snap_m
        ):
            raise RuntimeError(
                f"official start/navmesh mismatch: {start_snap_distance:.6f} m"
            )
        initial_dtg = geodesic_distance(pathfinder, start_position, official_goals)
        if not math.isfinite(initial_dtg):
            raise RuntimeError("official episode is unreachable from its start")

        goal_snap_distances = [
            float(
                np.linalg.norm(
                    np.asarray(pathfinder.snap_point(np.asarray(goal, dtype=np.float32)))
                    - np.asarray(goal, dtype=np.float32)
                )
            )
            for goal in official_goals
        ]
        finite_goal_snap_distances = [
            value for value in goal_snap_distances if math.isfinite(value)
        ]

        worker.reset(str(selected["identity_sha256"]))
        category = str(episode["object_category"])
        category_prompt = objectnav_category_prompt(category)

        # Match MTU3D/hm3d-online/ovon-nav.py: a goal-independent navigability
        # map plus fog-of-war supplies frontier candidates.  This is privileged
        # geometry, but contains no semantic goal location.
        map_resolution = int(args.official_frontier_map_resolution)
        top_down_map = get_topdown_map_from_sim(
            sim, map_resolution=map_resolution
        )
        fog_of_war_mask = np.zeros_like(top_down_map)
        area_threshold_px = convert_meters_to_pixel(
            args.official_frontier_area_m2, map_resolution, sim
        )
        visibility_distance_px = convert_meters_to_pixel(
            args.official_visibility_radius_m, map_resolution, sim
        )

        observations = sim.get_sensor_observations()
        point_rgb: list[np.ndarray] = []
        point_depth: list[np.ndarray] = []
        point_pose: list[np.ndarray] = []
        point_position: list[np.ndarray] = []
        goto_rgb: list[np.ndarray] = []
        goto_depth: list[np.ndarray] = []
        goto_pose: list[np.ndarray] = []
        goto_position: list[np.ndarray] = []
        visited_frontiers: set[tuple[float, ...]] = set()
        decision_trace: list[dict[str, Any]] = []
        action_trace: list[dict[str, Any]] = []
        path_length = 0.0
        collision_count = 0
        forward_count = 0
        stop_called = False
        step_count = 0
        termination_reason = "max_steps"
        initial_scan_completed = False
        started = time.perf_counter()

        def update_fog(agent_state: Any) -> None:
            nonlocal fog_of_war_mask
            fog_of_war_mask = reveal_fog_of_war(
                top_down_map=top_down_map,
                current_fog_of_war_mask=fog_of_war_mask,
                current_point=map_coors_to_pixel(
                    agent_state.position, top_down_map, sim
                ),
                current_angle=get_polar_angle(agent_state),
                fov=args.hfov_deg,
                max_line_len=visibility_distance_px,
                enable_debug_visualization=False,
            )

        def execute_action(
            sim_action: str,
            *,
            phase: str,
            decision_index: int,
            target_kind: str | None,
            follower_action_index: int | None = None,
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
            nonlocal observations, path_length, collision_count, forward_count, step_count
            previous = np.asarray(agent.get_state().position, dtype=np.float32)
            observations = sim.step(sim_action)
            agent_state = agent.get_state()
            current = np.asarray(agent_state.position, dtype=np.float32)
            displacement = float(np.linalg.norm(current - previous))
            path_length += displacement
            is_forward = sim_action == "move_forward"
            collision = bool(is_forward and observations.get("collided", False))
            forward_count += int(is_forward)
            collision_count += int(collision)
            step_count += 1

            rgb = np.asarray(observations["rgb"], dtype=np.uint8)[..., :3]
            depth = np.asarray(observations["depth"], dtype=np.float32).squeeze()
            pose = sensor_pose(agent_state)
            update_fog(agent_state)

            point_rgb.append(rgb.copy())
            point_depth.append(depth.copy())
            point_pose.append(pose.copy())
            point_position.append(current.copy())
            del point_rgb[:-args.observation_window]
            del point_depth[:-args.observation_window]
            del point_pose[:-args.observation_window]
            del point_position[:-args.observation_window]
            point_update = None
            if (
                policy == "nav3r_zplusm_mtu3d"
                and len(point_rgb) >= args.zplusm_reconstruction_window
            ):
                point_update = worker.scan_update(
                    rgb=np.stack(point_rgb),
                    depth=np.stack(point_depth),
                    poses=np.stack(point_pose),
                    agent_positions=np.stack(point_position),
                    scan_index=step_count - 1,
                )

            trace_action = {
                "move_forward": "MOVE_FORWARD",
                "turn_left": "TURN_LEFT",
                "turn_right": "TURN_RIGHT",
                "scan_turn_left": "TURN_LEFT",
            }[sim_action]
            goal_used = phase == "follower"
            action_record = {
                "step": step_count - 1,
                "phase": phase,
                "decision_index": int(decision_index),
                "action": trace_action,
                "sim_action": sim_action,
                "collision": collision,
                "displacement_m": displacement,
                "goal_category_used": goal_used,
                "goal_coordinates_used": False,
                "navmesh_used": phase == "follower",
                "follower_action_index": follower_action_index,
                "target_kind": target_kind,
                "point_cloud_update": point_update,
            }
            action_trace.append(action_record)
            scan_label = (
                "fixed 360 scan; goal withheld"
                if phase == "decision_scan"
                else "GGF executes model-selected waypoint"
            )
            writer.append_data(
                annotate(
                    rgb,
                    [
                        f"{policy} | step={step_count - 1} | decision={decision_index}",
                        f"phase={phase} | action={trace_action} | {scan_label}",
                        f"goal={category if goal_used else '[withheld]'} | target={target_kind or 'none'}",
                        f"navmesh follower={'yes' if phase == 'follower' else 'no'} | goal coordinates=never",
                        f"path={path_length:.2f}m | collisions={collision_count}",
                    ],
                )
            )
            return rgb, depth, pose, current, action_record

        decision_index = 0
        while step_count < args.max_steps:
            if step_count + args.initial_scan_turns > args.max_steps:
                termination_reason = "insufficient_budget_for_fixed_scan"
                break

            # Official MTU3D uniformly keeps at most six frames from travel to
            # the previous waypoint, then adds a fixed 12-view full rotation.
            if len(goto_rgb) > args.official_max_goto_views:
                sample_indices = np.linspace(
                    0,
                    len(goto_rgb) - 1,
                    args.official_max_goto_views,
                    dtype=np.int64,
                ).tolist()
                decision_rgb = [goto_rgb[index] for index in sample_indices]
                decision_depth = [goto_depth[index] for index in sample_indices]
                decision_pose = [goto_pose[index] for index in sample_indices]
                decision_position = [goto_position[index] for index in sample_indices]
            else:
                decision_rgb = list(goto_rgb)
                decision_depth = list(goto_depth)
                decision_pose = list(goto_pose)
                decision_position = list(goto_position)

            for _ in range(args.initial_scan_turns):
                rgb, depth, pose, position, _ = execute_action(
                    "turn_left",
                    phase="decision_scan",
                    decision_index=decision_index,
                    target_kind=None,
                )
                decision_rgb.append(rgb)
                decision_depth.append(depth)
                decision_pose.append(pose)
                decision_position.append(position)
            if decision_index == 0:
                initial_scan_completed = True

            agent_state = agent.get_state()
            agent_position = np.asarray(agent_state.position, dtype=np.float32)
            pixel_frontiers = detect_frontier_waypoints(
                top_down_map,
                fog_of_war_mask,
                area_threshold_px,
                xy=map_coors_to_pixel(
                    agent_state.position, top_down_map, sim
                )[::-1],
                enable_visualization=False,
            )
            if len(pixel_frontiers) == 0:
                raw_frontiers = np.empty((0, 3), dtype=np.float32)
            else:
                pixel_frontiers = np.asarray(pixel_frontiers)[:, ::-1]
                raw_frontiers = np.asarray(
                    pixel_to_map_coors(
                        pixel_frontiers,
                        agent_state.position,
                        top_down_map,
                        sim,
                    ),
                    dtype=np.float32,
                ).reshape(-1, 3)
            frontiers = np.asarray(
                [
                    waypoint
                    for waypoint in raw_frontiers
                    if tuple(np.round(waypoint, 1)) not in visited_frontiers
                ],
                dtype=np.float32,
            ).reshape(-1, 3)

            decision_started = time.perf_counter()
            target_decision = worker.decide(
                rgb=np.stack(decision_rgb),
                depth=np.stack(decision_depth),
                poses=np.stack(decision_pose),
                agent_positions=np.stack(decision_position),
                frontiers=frontiers,
                category=category,
                category_prompt=category_prompt,
                decision_index=decision_index,
                # ZPlusM was updated target-free after every preceding action.
                update_geometry=False,
            )
            training_teacher = None
            if args.training_cache_root is not None:
                training_cache_path = target_decision["details"].get(
                    "training_cache_path"
                )
                if not training_cache_path:
                    raise RuntimeError(
                        "collector decision has no synchronized training cache"
                    )
                training_teacher = training_teacher_label(
                    pathfinder=pathfinder,
                    agent_position=agent_position,
                    official_goals=official_goals,
                    details=target_decision["details"],
                    object_distance_m=args.teacher_object_distance_m,
                )
                append_jsonl(
                    args.teacher_label_output,
                    {
                        **training_teacher,
                        "episode_identity_sha256": str(
                            selected["identity_sha256"]
                        ),
                        "scene_id": str(selected["scene_id"]),
                        "episode_id": str(selected["episode_id"]),
                        "decision_index": int(decision_index),
                        "object_category": category,
                        "training_cache_path": str(training_cache_path),
                        "point_cache_contains_goal_coordinates": False,
                        "split": str(args.split),
                        "training_collection_role": str(
                            args.training_collection_role
                        ),
                    },
                )
            model_target = np.asarray(
                target_decision["target_world"], dtype=np.float32
            )
            is_object_target = bool(target_decision["is_object_target"])
            if not is_object_target:
                visited_frontiers.add(tuple(np.round(model_target, 1)))

            island_index = pathfinder.get_island(agent_position)
            snapped_target = np.asarray(
                pathfinder.snap_point(
                    point=model_target, island_index=island_index
                ),
                dtype=np.float32,
            )
            target_snap_distance = float(np.linalg.norm(snapped_target - model_target))
            follower_error = None
            follower_actions: list[Any] = []
            if not np.isfinite(snapped_target).all():
                follower_error = "model waypoint could not be snapped on the agent island"
            else:
                follower = habitat_sim.GreedyGeodesicFollower(
                    pathfinder,
                    agent,
                    forward_key="move_forward",
                    left_key="turn_left",
                    right_key="turn_right",
                )
                try:
                    follower_actions = list(follower.find_path(snapped_target))
                except Exception as error:
                    follower_error = f"{type(error).__name__}: {error}"

            decision_record = {
                "step_before_decision": int(step_count),
                "decision_index": int(decision_index),
                "official_goal_category": category,
                "goal_prompt": category_prompt,
                "input_view_count": int(len(decision_rgb)),
                "goto_view_count": int(len(decision_rgb) - args.initial_scan_turns),
                "scan_view_count": int(args.initial_scan_turns),
                "raw_frontier_count": int(len(raw_frontiers)),
                "unvisited_frontier_count": int(len(frontiers)),
                "model_target_world": model_target.astype(float).tolist(),
                "is_object_target": is_object_target,
                "follower_input_world": snapped_target.astype(float).tolist(),
                "follower_input_source": "snap(model_target_world, agent_island)",
                "follower_uses_official_goal_coordinates": False,
                "model_target_snap_distance_m": target_snap_distance,
                "follower_actions_planned": int(
                    sum(action is not None for action in follower_actions)
                ),
                "follower_error": follower_error,
                "details": target_decision["details"],
                "zplusm_runtime": target_decision.get("zplusm_runtime"),
                "zplusm_error": target_decision.get("zplusm_error"),
                "worker_seconds": target_decision.get("worker_seconds"),
                "roundtrip_seconds": float(time.perf_counter() - decision_started),
                "training_teacher": training_teacher,
            }
            decision_trace.append(decision_record)

            if follower_error is not None:
                termination_reason = "official_follower_failure"
                break

            goto_rgb = []
            goto_depth = []
            goto_pose = []
            goto_position = []
            executed_follower_actions = 0
            for follower_action_index, follower_action in enumerate(follower_actions):
                if follower_action is None:
                    continue
                if step_count >= args.max_steps:
                    break
                if follower_action not in ("move_forward", "turn_left", "turn_right"):
                    raise RuntimeError(
                        f"unexpected GreedyGeodesicFollower action: {follower_action!r}"
                    )
                rgb, depth, pose, position, _ = execute_action(
                    str(follower_action),
                    phase="follower",
                    decision_index=decision_index,
                    target_kind="object" if is_object_target else "frontier",
                    follower_action_index=follower_action_index,
                )
                goto_rgb.append(rgb)
                goto_depth.append(depth)
                goto_pose.append(pose)
                goto_position.append(position)
                executed_follower_actions += 1
            decision_record["follower_actions_executed"] = executed_follower_actions
            decision_record["follower_endpoint_world"] = np.asarray(
                agent.get_state().position, dtype=float
            ).tolist()
            decision_record["follower_endpoint_error_m"] = float(
                np.linalg.norm(
                    np.asarray(agent.get_state().position, dtype=np.float32)
                    - snapped_target
                )
            )

            if is_object_target:
                if step_count < args.max_steps:
                    current_observations = sim.get_sensor_observations()
                    rgb = np.asarray(current_observations["rgb"], dtype=np.uint8)[..., :3]
                    writer.append_data(
                        annotate(
                            rgb,
                            [
                                f"{policy} | step={step_count} | decision={decision_index}",
                                "action=STOP | MTU3D selected an object waypoint",
                                f"goal={category} | endpoint error={decision_record['follower_endpoint_error_m']:.3f}m",
                                "STOP uses model decision only; evaluator view points are not queried",
                            ],
                        )
                    )
                    action_trace.append(
                        {
                            "step": step_count,
                            "phase": "stop",
                            "decision_index": decision_index,
                            "action": "STOP",
                            "collision": False,
                            "displacement_m": 0.0,
                            "goal_category_used": True,
                            "goal_coordinates_used": False,
                            "navmesh_used": False,
                            "stop_reason": "mtu3d_object_decision_after_follower_arrival",
                        }
                    )
                    step_count += 1
                    stop_called = True
                    termination_reason = "model_object_stop"
                else:
                    termination_reason = "object_waypoint_arrived_without_stop_budget"
                break

            decision_index += 1

        final_position = np.asarray(agent.get_state().position, dtype=np.float32)
        final_dtg = geodesic_distance(pathfinder, final_position, official_goals)
        metrics = official_objectnav_metrics(
            initial_dtg_m=initial_dtg,
            final_dtg_m=final_dtg,
            path_length_m=path_length,
            stop_called=stop_called,
            success_distance_m=args.success_distance,
        )
        return {
            "schema": "nav3r-hm3d-objectnav-mtu3d-ggf/v16",
            "status": "complete",
            "policy": policy,
            "identity_sha256": selected["identity_sha256"],
            "scene_id": selected["scene_id"],
            "episode_id": selected["episode_id"],
            "episode_index": selected["episode_index"],
            "object_category": category,
            "success": metrics["success"],
            "spl": metrics["spl"],
            "soft_spl": metrics["soft_spl"],
            "initial_dtg_m": initial_dtg,
            "final_dtg_m": final_dtg,
            "path_length_m": path_length,
            "stop_called": stop_called,
            "steps": int(step_count),
            "decision_count": len(decision_trace),
            "collisions": int(collision_count),
            "forward_actions": int(forward_count),
            "collision_per_action_rate": collision_count / max(step_count, 1),
            "collision_per_forward_rate": collision_count / max(forward_count, 1),
            "runtime_seconds": float(time.perf_counter() - started),
            "termination_reason": termination_reason,
            "video": str(video_path),
            "video_frame_count": int(len(action_trace)),
            "initial_scan_completed": initial_scan_completed,
            "initial_scan_steps": int(args.initial_scan_turns),
            "initial_scan_turn_degrees": float(args.initial_scan_turn_degrees),
            "scan_before_every_decision": True,
            "official_max_goto_views": int(args.official_max_goto_views),
            "official_frontier_source": "MTU3D top_down_map + fog_of_war",
            "official_visibility_radius_m": float(args.official_visibility_radius_m),
            "low_level_controller": "Habitat GreedyGeodesicFollower",
            "low_level_controller_is_oracle_navmesh_executor": True,
            "follower_input": "snap(model-selected waypoint, agent island)",
            "follower_receives_goal_coordinates": False,
            "policy_receives_goal_coordinates": False,
            "stop_uses_goal_coordinates": False,
            "evaluation_only_uses_official_goal_viewpoints": True,
            "distance_to": "VIEW_POINTS",
            "success_distance_m": float(args.success_distance),
            "official_start_navmesh_snap_distance_m": start_snap_distance,
            "official_goal_viewpoint_count": len(official_goals),
            "navmesh_aligned_official_goal_viewpoint_count": sum(
                int(math.isfinite(value) and value <= args.maximum_navmesh_snap_m)
                for value in goal_snap_distances
            ),
            "official_goal_navmesh_snap_distance_min_m": min(
                finite_goal_snap_distances
            ),
            "official_goal_navmesh_snap_distance_max_m": max(
                finite_goal_snap_distances
            ),
            "evaluation_uses_all_official_goal_viewpoints": True,
            "action_trace": action_trace,
            "decision_trace": decision_trace,
        }
    finally:
        writer.close()
        sim.close()


def append_jsonl(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(payload, ensure_ascii=False) + "\n")


def read_records(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for path in paths:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8") as stream:
            records.extend(json.loads(line) for line in stream if line.strip())
    return records


def mean(records: list[dict[str, Any]], key: str) -> float:
    return float(np.mean([float(record[key]) for record in records]))


def bootstrap_interval(values: np.ndarray, *, seed: int, samples: int = 10_000) -> list[float]:
    if len(values) == 1:
        return [float(values[0]), float(values[0])]
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(samples, len(values)))
    means = values[indices].mean(axis=1)
    return [float(value) for value in np.percentile(means, [2.5, 97.5])]


def aggregate(output_root: Path, record_paths: list[Path], selection: list[dict[str, Any]]) -> dict[str, Any]:
    records = [record for record in read_records(record_paths) if record.get("status") == "complete"]
    by_policy = {policy: [r for r in records if r["policy"] == policy] for policy in POLICIES}
    expected_ids = {item["identity_sha256"] for item in selection}
    for policy, values in by_policy.items():
        observed = {item["identity_sha256"] for item in values}
        if observed != expected_ids or len(values) != len(expected_ids):
            raise RuntimeError(f"{policy} pairing incomplete: {len(values)}/{len(expected_ids)}")
    indexed = {
        policy: {record["identity_sha256"]: record for record in values}
        for policy, values in by_policy.items()
    }
    metrics = ("success", "spl", "soft_spl", "final_dtg_m", "collision_per_action_rate")
    summary: dict[str, Any] = {
        "schema": "nav3r-hm3d-objectnav-mtu3d-ggf/v16",
        "status": "complete",
        "episode_count": len(selection),
        "paired": True,
        "policies": {},
        "paired_delta_nav3r_minus_baseline": {},
        "official_goal_coordinates_passed_to_policy": False,
        "oracle_shortest_path_controller_used": True,
        "oracle_controller_scope": "model-selected waypoint only",
        "follower_receives_goal_coordinates": False,
    }
    for policy, values in by_policy.items():
        summary["policies"][policy] = {
            "episode_count": len(values),
            **{key: mean(values, key) for key in metrics},
            "mean_initial_dtg_m": mean(values, "initial_dtg_m"),
            "mean_path_length_m": mean(values, "path_length_m"),
            "mean_steps": mean(values, "steps"),
            "mean_decisions": mean(values, "decision_count"),
            "collision_per_forward_rate": (
                sum(int(item["collisions"]) for item in values)
                / max(sum(int(item["forward_actions"]) for item in values), 1)
            ),
        }
    ordered_ids = [item["identity_sha256"] for item in selection]
    for offset, metric in enumerate(metrics):
        deltas = np.asarray(
            [
                float(indexed["nav3r_zplusm_mtu3d"][identity][metric])
                - float(indexed["mtu3d_baseline"][identity][metric])
                for identity in ordered_ids
            ],
            dtype=np.float64,
        )
        summary["paired_delta_nav3r_minus_baseline"][metric] = {
            "mean": float(deltas.mean()),
            "bootstrap_95_percent_ci": bootstrap_interval(deltas, seed=20260814 + offset),
            "wins": int((deltas > 1.0e-12).sum()),
            "ties": int((np.abs(deltas) <= 1.0e-12).sum()),
            "losses": int((deltas < -1.0e-12).sum()),
        }
    nav_decisions = [
        decision
        for record in by_policy["nav3r_zplusm_mtu3d"]
        for decision in record["decision_trace"]
    ]
    active = [
        decision
        for decision in nav_decisions
        if decision["details"].get("nav3r_point_branch_active")
    ]
    summary["nav3r_audit"] = {
        "decision_count": len(nav_decisions),
        "point_branch_active_count": len(active),
        "point_branch_active_rate": len(active) / max(len(nav_decisions), 1),
        "zplusm_error_count": sum(bool(item.get("zplusm_error")) for item in nav_decisions),
        "decision_argmax_equal_all": all(
            bool(item["details"].get("nav3r_decision_argmax_equal")) for item in active
        ),
        "decision_max_abs_delta": max(
            [float(item["details"].get("nav3r_decision_max_abs_delta", 0.0)) for item in active]
            or [0.0]
        ),
        "point_memory_append_enabled_any": any(
            bool(item["details"].get("ptv3_point_memory_append_enabled")) for item in active
        ),
        "point_decision_residual_enabled_any": any(
            bool(item["details"].get("ptv3_point_decision_residual_enabled")) for item in active
        ),
    }
    write_json(output_root / "summary.json", summary)
    flat_path = output_root / "episodes.csv"
    columns = [
        "policy", "identity_sha256", "scene_id", "episode_id", "object_category",
        "success", "spl", "soft_spl", "initial_dtg_m", "final_dtg_m",
        "path_length_m", "steps", "decision_count", "collisions",
        "collision_per_action_rate", "runtime_seconds", "video",
    ]
    with flat_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--scene-root", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--policy", choices=POLICIES)
    parser.add_argument("--indices", default="")
    parser.add_argument("--episode-count", type=int, default=12)
    parser.add_argument("--maximum-episodes-per-scene", type=int, default=1)
    parser.add_argument("--selection-seed", type=int, default=20260814)
    parser.add_argument("--gpu-index", type=int, default=0)
    parser.add_argument("--sensor-width", type=int, default=480)
    parser.add_argument("--sensor-height", type=int, default=640)
    parser.add_argument("--hfov-deg", type=float, default=42.0)
    parser.add_argument("--max-steps", type=int, default=500)
    parser.add_argument("--initial-scan-turns", type=int, default=0)
    parser.add_argument("--initial-scan-turn-degrees", type=float, default=15.0)
    parser.add_argument("--official-frontier-map-resolution", type=int, default=512)
    parser.add_argument("--official-frontier-area-m2", type=float, default=9.0)
    parser.add_argument("--official-visibility-radius-m", type=float, default=3.0)
    parser.add_argument("--official-max-goto-views", type=int, default=6)
    parser.add_argument("--zplusm-reconstruction-window", type=int, default=2)
    parser.add_argument(
        "--maximum-navmesh-snap-m",
        type=float,
        default=1.0e-4,
        help=(
            "Optional custom selection-time snap audit. Pass 'inf' to use "
            "official episode validity without this non-official filter."
        ),
    )
    parser.add_argument(
        "--decision-interval", type=int, default=0,
        help="deprecated; strict v5 requires 0 and uses waypoint commitment",
    )
    parser.add_argument("--observation-window", type=int, default=8)
    parser.add_argument("--success-distance", type=float, default=0.10)
    parser.add_argument("--object-stop-distance", type=float, default=0.75)
    parser.add_argument("--object-confirmations-required", type=int, default=2)
    parser.add_argument("--object-confirmation-radius", type=float, default=1.0)
    parser.add_argument("--move-forward-step", type=float, default=0.25)
    parser.add_argument("--minimum-forward-displacement", type=float, default=0.05)
    parser.add_argument("--navigation-turn-degrees", type=float, default=30.0)
    parser.add_argument("--turn-threshold-deg", type=float, default=15.0)
    parser.add_argument("--forward-clearance", type=float, default=0.35)
    parser.add_argument("--frontier-reached-distance", type=float, default=0.50)
    parser.add_argument("--visited-frontier-radius", type=float, default=0.80)
    parser.add_argument("--maximum-waypoint-actions", type=int, default=40)
    parser.add_argument("--maximum-waypoint-collisions", type=int, default=2)
    parser.add_argument("--maximum-nonprogress-actions", type=int, default=12)
    parser.add_argument("--maximum-alternating-turn-actions", type=int, default=6)
    parser.add_argument("--maximum-frontier-terminal-turns", type=int, default=6)
    parser.add_argument("--planner-lookahead", type=float, default=0.60)
    parser.add_argument(
        "--planner-subgoal-reached-distance", type=float, default=0.25
    )
    parser.add_argument("--planner-obstacle-inflation-cells", type=int, default=1)
    parser.add_argument("--object-terminal-stop-distance", type=float, default=0.35)
    parser.add_argument("--maximum-object-target-snap", type=float, default=1.00)
    parser.add_argument("--video-fps", type=float, default=6.0)
    parser.add_argument("--mtu3d-python", type=Path)
    parser.add_argument("--worker-script", type=Path)
    parser.add_argument("--mtu3d-root", type=Path)
    parser.add_argument("--stage1-checkpoint", type=Path)
    parser.add_argument("--stage2-checkpoint", type=Path)
    parser.add_argument("--sonata-checkpoint", type=Path)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--fastsam-checkpoint", type=Path)
    parser.add_argument("--sonata-source", type=Path)
    parser.add_argument("--fastsam-source-parent", type=Path)
    parser.add_argument("--zplusm-weights", type=Path)
    parser.add_argument("--mvsplat-checkpoint", type=Path)
    parser.add_argument("--mvsplat-config", type=Path)
    parser.add_argument("--hf-home", type=Path)
    parser.add_argument("--torch-home", type=Path)
    parser.add_argument("--hf-endpoint", default="https://hf-mirror.com")
    parser.add_argument("--training-cache-root", type=Path)
    parser.add_argument("--teacher-label-output", type=Path)
    parser.add_argument("--collector-baseline-policy", action="store_true")
    parser.add_argument("--teacher-object-distance-m", type=float, default=1.0)
    parser.add_argument(
        "--training-collection-role",
        choices=("official_train", "scene_disjoint_val_development"),
        default="official_train",
    )
    parser.add_argument(
        "--heldout-selection",
        type=Path,
        help=(
            "Frozen final selection required when collecting a development "
            "subset from val because official train scene assets are unavailable."
        ),
    )
    parser.add_argument("--selection-only", action="store_true")
    parser.add_argument(
        "--selection-candidates-per-category",
        type=int,
        default=0,
        help=(
            "Optional deterministic cap applied before expensive simulator "
            "validation. Zero validates the complete official candidate pool."
        ),
    )
    parser.add_argument("--selection-template", type=Path)
    parser.add_argument(
        "--exclude-selection", type=Path, action="append", default=[]
    )
    parser.add_argument(
        "--exclude-model-result", type=Path, action="append", default=[]
    )
    parser.add_argument("--aggregate-only", action="store_true")
    parser.add_argument("--record", type=Path, action="append", default=[])
    return parser.parse_args()


def require_runtime(args: argparse.Namespace) -> None:
    paths = (
        args.mtu3d_python, args.worker_script, args.mtu3d_root,
        args.stage1_checkpoint, args.stage2_checkpoint, args.sonata_checkpoint,
        args.adapter, args.fastsam_checkpoint, args.sonata_source,
        args.fastsam_source_parent, args.zplusm_weights, args.mvsplat_checkpoint,
        args.mvsplat_config, args.hf_home, args.torch_home,
    )
    if any(path is None for path in paths):
        raise ValueError("all MTU3D/Nav3R runtime paths are required")
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"missing runtime paths: {missing}")


def main() -> None:
    args = parse_args()
    args.output_root.mkdir(parents=True, exist_ok=True)
    args.heldout_selection_sha256 = None
    args.heldout_scene_overlap_count = None
    args.heldout_identity_overlap_count = None
    if args.training_cache_root is not None:
        if args.training_collection_role == "official_train":
            if args.split != "train":
                raise ValueError(
                    "official-train teacher collection requires --split train"
                )
            if args.heldout_selection is not None:
                raise ValueError(
                    "official-train collection must not claim a val heldout file"
                )
        elif args.training_collection_role == "scene_disjoint_val_development":
            if args.split != "val":
                raise ValueError(
                    "scene-disjoint val development collection requires --split val"
                )
            if args.heldout_selection is None:
                raise ValueError(
                    "val development collection requires --heldout-selection"
                )
            if not args.heldout_selection.is_file():
                raise FileNotFoundError(args.heldout_selection)
        else:
            raise ValueError(
                f"unsupported training collection role: {args.training_collection_role}"
            )
        if args.policy not in (None, "nav3r_zplusm_mtu3d"):
            raise ValueError("training-cache collection requires the point policy")
        if not args.collector_baseline_policy:
            raise ValueError(
                "training collection must use the frozen MTU3D baseline rollout"
            )
        args.training_cache_root.mkdir(parents=True, exist_ok=True)
        if args.teacher_label_output is None:
            args.teacher_label_output = args.output_root / "teacher_labels.jsonl"
        args.teacher_label_output.parent.mkdir(parents=True, exist_ok=True)
    elif args.teacher_label_output is not None or args.collector_baseline_policy:
        raise ValueError(
            "teacher-label/collector flags require --training-cache-root"
        )
    if args.selection_only:
        excluded_development_scene_ids: set[str] = set()
        excluded_development_identity_ids: set[str] = set()
        excluded_model_scene_ids: set[str] = set()
        excluded_scene_ids: set[str] = set()
        excluded_identity_ids: set[str] = set()
        excluded_selection_sha256: list[str] = []
        excluded_model_result_sha256: list[str] = []
        for exclusion_path in args.exclude_selection:
            exclusion = json.loads(exclusion_path.read_text(encoding="utf-8"))
            excluded_selection_sha256.append(sha256_file(exclusion_path))
            for item in exclusion["episodes"]:
                scene_id = str(item["scene_id"])
                identity = str(item["identity_sha256"])
                excluded_development_scene_ids.add(scene_id)
                excluded_development_identity_ids.add(identity)
                excluded_scene_ids.add(scene_id)
                excluded_identity_ids.add(identity)
        for model_result_path in args.exclude_model_result:
            model_result = json.loads(
                model_result_path.read_text(encoding="utf-8")
            )
            excluded_model_result_sha256.append(
                sha256_file(model_result_path)
            )
            for split_key in ("train_scenes", "validation_scenes"):
                for item in model_result.get(split_key, []):
                    scene_id = str(item["scene_id"])
                    excluded_model_scene_ids.add(scene_id)
                    excluded_scene_ids.add(scene_id)
        official_candidates = collect_official_episodes(
            args.dataset_root, args.split
        )
        official_candidates = [
            candidate
            for candidate in official_candidates
            if str(candidate["scene_id"]) not in excluded_scene_ids
            and str(candidate["identity_sha256"]) not in excluded_identity_ids
        ]
        candidates = balanced_candidates(
            official_candidates,
            seed=args.selection_seed,
        )
        if args.selection_candidates_per_category < 0:
            raise ValueError(
                "selection-candidates-per-category must be non-negative"
            )
        if args.selection_candidates_per_category:
            capped_counts: dict[str, int] = {}
            capped_candidates = []
            for candidate in candidates:
                category = str(candidate["object_category"])
                count = capped_counts.get(category, 0)
                if count >= args.selection_candidates_per_category:
                    continue
                capped_candidates.append(candidate)
                capped_counts[category] = count + 1
            candidates = capped_candidates
        selection_template_sha256 = None
        if args.selection_template is not None:
            template_payload = json.loads(
                args.selection_template.read_text(encoding="utf-8")
            )
            template_ids = [
                str(item["identity_sha256"])
                for item in template_payload["episodes"]
            ]
            by_identity = {
                str(item["identity_sha256"]): item for item in candidates
            }
            missing_template_ids = [
                identity for identity in template_ids if identity not in by_identity
            ]
            if missing_template_ids:
                raise RuntimeError(
                    f"selection template identities missing: {missing_template_ids}"
                )
            candidates = [dict(by_identity[identity]) for identity in template_ids]
            args.episode_count = len(candidates)
            selection_template_sha256 = sha256_file(args.selection_template)
        categories = ("bed", "chair", "plant", "sofa", "toilet", "tv_monitor")
        if args.maximum_episodes_per_scene < 1:
            raise ValueError("maximum-episodes-per-scene must be positive")
        if args.episode_count % len(categories) != 0:
            raise ValueError(
                "episode-count must be divisible by the six official ObjectNav categories"
            )
        per_category = args.episode_count // len(categories)
        category_counts = {category: 0 for category in categories}
        selected_scenes: set[str] = set()
        selected_identity_ids: set[str] = set()
        scene_episode_counts: dict[str, int] = {}
        selection: list[dict[str, Any]] = []

        # Validate each HM3D scene in one simulator load. The official candidate
        # pool contains many episodes per scene; reloading the same GLB/navmesh
        # for every start is equivalent but needlessly slow. Selection below is
        # still performed in the original deterministic candidate order.
        by_scene: dict[str, list[dict[str, Any]]] = {}
        for candidate in candidates:
            by_scene.setdefault(str(candidate["scene_id"]), []).append(candidate)
        valid_candidates: dict[str, dict[str, Any]] = {}
        # The official ObjectNav dataset already defines valid episodes. A
        # finite threshold is an optional asset-alignment audit, not an
        # official episode filter. ``inf`` disables the custom filter while
        # retaining snap distances and geodesic reachability as diagnostics.
        navmesh_snap_filter_enabled = math.isfinite(
            args.maximum_navmesh_snap_m
        )
        for scene_id in sorted(by_scene):
            scene_candidates = by_scene[scene_id]
            content = load_gzip_json(Path(scene_candidates[0]["content_path"]))
            scene, navmesh = resolve_scene_assets(args.scene_root, scene_id)
            sim = make_simulator(
                scene=scene, navmesh=navmesh, gpu_index=args.gpu_index,
                width=64, height=64, hfov_deg=args.hfov_deg,
            )
            goal_cache: dict[str, tuple[list[list[float]], list[float]]] = {}
            try:
                for candidate in scene_candidates:
                    episode = content["episodes"][int(candidate["episode_index"])]
                    start = np.asarray(episode["start_position"], dtype=np.float32)
                    snapped_start = np.asarray(
                        sim.pathfinder.snap_point(start), dtype=np.float32
                    )
                    start_snap_distance = float(
                        np.linalg.norm(snapped_start - start)
                    )
                    if (
                        not math.isfinite(start_snap_distance)
                        or (
                            navmesh_snap_filter_enabled
                            and start_snap_distance
                            > args.maximum_navmesh_snap_m
                        )
                    ):
                        continue
                    goal_key = str(
                        episode.get("goals_key")
                        or episode.get("object_category")
                    )
                    if goal_key not in goal_cache:
                        goals = episode_goal_positions(content, episode)
                        goal_snap_distances = [
                            float(
                                np.linalg.norm(
                                    np.asarray(
                                        sim.pathfinder.snap_point(
                                            np.asarray(goal, dtype=np.float32)
                                        ),
                                        dtype=np.float32,
                                    )
                                    - np.asarray(goal, dtype=np.float32)
                                )
                            )
                            for goal in goals
                        ]
                        goal_cache[goal_key] = (goals, goal_snap_distances)
                    goals, goal_snap_distances = goal_cache[goal_key]
                    finite_goal_snap_distances = [
                        value
                        for value in goal_snap_distances
                        if math.isfinite(value)
                    ]
                    if not finite_goal_snap_distances:
                        continue
                    # Reachability is evaluator-only validity checking. Neither
                    # these goal coordinates nor this distance enters policy input.
                    distance = geodesic_distance(
                        sim.pathfinder, start, goals
                    )
                    if not math.isfinite(distance):
                        continue
                    validated = dict(candidate)
                    validated["runtime_initial_dtg_m_audit"] = distance
                    validated["start_navmesh_snap_distance_m_audit"] = (
                        start_snap_distance
                    )
                    validated["goal_navmesh_snap_distance_max_m_audit"] = max(
                        finite_goal_snap_distances
                    )
                    validated["goal_navmesh_snap_distance_min_m_audit"] = min(
                        finite_goal_snap_distances
                    )
                    aligned_goal_viewpoint_count = sum(
                        int(
                            math.isfinite(value)
                            and (
                                not navmesh_snap_filter_enabled
                                or value <= args.maximum_navmesh_snap_m
                            )
                        )
                        for value in goal_snap_distances
                    )
                    validated["official_goal_viewpoint_count_audit"] = len(goals)
                    validated[
                        "navmesh_aligned_official_goal_viewpoint_count_audit"
                    ] = aligned_goal_viewpoint_count
                    valid_candidates[str(candidate["identity_sha256"])] = validated
            finally:
                sim.close()

        for candidate in candidates:
            validated = valid_candidates.get(str(candidate["identity_sha256"]))
            if validated is None:
                continue
            category = str(validated["object_category"])
            if category_counts[category] >= per_category:
                continue
            # One episode per scene prevents a few large scenes from dominating
            # this small, balanced audit set.
            if validated["scene_id"] in selected_scenes:
                continue
            selection.append(validated)
            selected_scenes.add(str(validated["scene_id"]))
            selected_identity_ids.add(str(validated["identity_sha256"]))
            scene_episode_counts[str(validated["scene_id"])] = 1
            category_counts[category] += 1
            if len(selection) == args.episode_count:
                break
        # Preserve the maximum possible scene diversity first.  If a fully
        # held-out category has fewer unique scenes than requested, backfill
        # with a distinct official episode from an already selected scene up
        # to the explicit cap.  No episode identity is ever repeated.
        if (
            len(selection) < args.episode_count
            and args.maximum_episodes_per_scene > 1
        ):
            for candidate in candidates:
                validated = valid_candidates.get(
                    str(candidate["identity_sha256"])
                )
                if validated is None:
                    continue
                identity = str(validated["identity_sha256"])
                if identity in selected_identity_ids:
                    continue
                category = str(validated["object_category"])
                if category_counts[category] >= per_category:
                    continue
                scene_id = str(validated["scene_id"])
                scene_count = scene_episode_counts.get(scene_id, 0)
                if scene_count >= args.maximum_episodes_per_scene:
                    continue
                selection.append(validated)
                selected_scenes.add(scene_id)
                selected_identity_ids.add(identity)
                scene_episode_counts[scene_id] = scene_count + 1
                category_counts[category] += 1
                if len(selection) == args.episode_count:
                    break
        if len(selection) != args.episode_count:
            raise RuntimeError(
                f"only {len(selection)} reachable held-out episodes selected; "
                f"category_counts={category_counts}"
            )
        payload = {
            "schema": "nav3r-hm3d-objectnav-selection/v6-heldout-model",
            "dataset": "official HM3D ObjectNav-v2",
            "split": args.split,
            "seed": args.selection_seed,
            "episode_count": len(selection),
            "category_counts": category_counts,
            "unique_scene_count": len(selected_scenes),
            "maximum_episodes_per_scene": int(
                args.maximum_episodes_per_scene
            ),
            "selection_candidates_per_category": int(
                args.selection_candidates_per_category
            ),
            "requires_unique_scenes": bool(
                args.maximum_episodes_per_scene == 1
            ),
            "duplicate_scene_episode_count": (
                len(selection) - len(selected_scenes)
            ),
            "scene_episode_counts": dict(sorted(scene_episode_counts.items())),
            "uses_goal_coordinates_for_policy": False,
            "maximum_navmesh_snap_m": (
                float(args.maximum_navmesh_snap_m)
                if navmesh_snap_filter_enabled
                else None
            ),
            "navmesh_snap_filter_mode": (
                "finite_threshold_custom_audit"
                if navmesh_snap_filter_enabled
                else "disabled_official_episode_validity"
            ),
            "requires_start_on_navmesh": navmesh_snap_filter_enabled,
            "requires_at_least_one_goal_viewpoint_on_navmesh": False,
            "filters_off_navmesh_goal_viewpoints_for_evaluation": False,
            "evaluation_uses_all_official_goal_viewpoints": True,
            "excluded_scene_ids": sorted(excluded_scene_ids),
            "excluded_identity_ids": sorted(excluded_identity_ids),
            "excluded_development_scene_ids": sorted(
                excluded_development_scene_ids
            ),
            "excluded_development_identity_ids": sorted(
                excluded_development_identity_ids
            ),
            "excluded_model_scene_ids": sorted(excluded_model_scene_ids),
            "excluded_selection_file_sha256": sorted(
                excluded_selection_sha256
            ),
            "excluded_model_result_file_sha256": sorted(
                excluded_model_result_sha256
            ),
            "development_scene_overlap_count": 0,
            "model_scene_overlap_count": 0,
            "selection_template_sha256": selection_template_sha256,
            "episodes": selection,
        }
        payload["selection_sha256"] = canonical_sha(payload)
        write_json(args.selection, payload)
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    selection = selection_payload["episodes"]
    if (
        args.training_cache_root is not None
        and args.training_collection_role == "scene_disjoint_val_development"
    ):
        heldout_payload = json.loads(
            args.heldout_selection.read_text(encoding="utf-8")
        )
        heldout_hash = sha256_file(args.heldout_selection)
        development_scene_ids = {
            str(item["scene_id"]) for item in selection
        }
        development_identity_ids = {
            str(item["identity_sha256"]) for item in selection
        }
        heldout_scene_ids = {
            str(item["scene_id"]) for item in heldout_payload["episodes"]
        }
        heldout_identity_ids = {
            str(item["identity_sha256"])
            for item in heldout_payload["episodes"]
        }
        scene_overlap = development_scene_ids & heldout_scene_ids
        identity_overlap = development_identity_ids & heldout_identity_ids
        if scene_overlap or identity_overlap:
            raise RuntimeError(
                "development/heldout leakage: "
                f"scenes={sorted(scene_overlap)}, identities={sorted(identity_overlap)}"
            )
        recorded_exclusions = set(
            selection_payload.get("excluded_selection_file_sha256", [])
        )
        if heldout_hash not in recorded_exclusions:
            raise RuntimeError(
                "development selection was not generated with the exact frozen "
                "heldout selection passed via --exclude-selection"
            )
        args.heldout_selection_sha256 = heldout_hash
        args.heldout_scene_overlap_count = 0
        args.heldout_identity_overlap_count = 0
    if args.aggregate_only:
        summary = aggregate(args.output_root, args.record, selection)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return
    require_runtime(args)
    if args.policy is None:
        raise ValueError("--policy is required for episode execution")
    if (args.sensor_width, args.sensor_height) != (480, 640):
        raise ValueError(
            "strict ObjectNav-v2 alignment requires a 480x640 RGB-D camera"
        )
    if not math.isclose(args.hfov_deg, 42.0, abs_tol=1.0e-9):
        raise ValueError("strict ObjectNav-v2 alignment requires hfov=42 degrees")
    if not 0 <= args.initial_scan_turns < args.max_steps:
        raise ValueError("initial-scan-turns must be in [0, max-steps)")
    if args.initial_scan_turn_degrees <= 0:
        raise ValueError("initial-scan-turn-degrees must be positive")
    if args.initial_scan_turns and not math.isclose(
        args.initial_scan_turns * args.initial_scan_turn_degrees,
        360.0,
        abs_tol=1.0e-6,
    ):
        raise ValueError("initial scan must complete exactly 360 degrees")
    if args.initial_scan_turns != 12 or not math.isclose(
        args.initial_scan_turn_degrees, 30.0, abs_tol=1.0e-9
    ):
        raise ValueError(
            "official MTU3D online alignment requires 12 x 30-degree scans"
        )
    if args.official_frontier_map_resolution != 512:
        raise ValueError("official MTU3D frontier map resolution must be 512")
    if not math.isclose(args.official_frontier_area_m2, 9.0, abs_tol=1.0e-9):
        raise ValueError("official MTU3D frontier area threshold must be 9 m^2")
    if not math.isclose(args.official_visibility_radius_m, 3.0, abs_tol=1.0e-9):
        raise ValueError("official MTU3D visibility radius must be 3 m")
    if args.official_max_goto_views != 6:
        raise ValueError("official MTU3D goto observation cap must be 6")
    if not 2 <= args.zplusm_reconstruction_window <= args.observation_window:
        raise ValueError(
            "zplusm-reconstruction-window must be in [2, observation-window]"
        )
    if args.maximum_navmesh_snap_m < 0:
        raise ValueError("maximum-navmesh-snap-m must be non-negative")
    if args.teacher_object_distance_m <= 0:
        raise ValueError("teacher-object-distance-m must be positive")
    if args.decision_interval != 0:
        raise ValueError(
            "strict waypoint-commitment protocol requires --decision-interval 0"
        )
    if min(
        args.maximum_waypoint_actions,
        args.maximum_waypoint_collisions,
        args.maximum_nonprogress_actions,
        args.maximum_alternating_turn_actions,
        args.maximum_frontier_terminal_turns,
    ) < 1:
        raise ValueError("waypoint commitment limits must be positive")
    if args.planner_subgoal_reached_distance <= 0:
        raise ValueError("planner subgoal reached distance must be positive")
    if args.visited_frontier_radius <= 0:
        raise ValueError("visited-frontier-radius must be positive")
    if args.planner_obstacle_inflation_cells < 0:
        raise ValueError("planner obstacle inflation must be non-negative")
    if args.navigation_turn_degrees <= 0:
        raise ValueError("navigation turn degrees must be positive")
    if not 0 < args.minimum_forward_displacement <= args.move_forward_step:
        raise ValueError(
            "minimum forward displacement must be in (0, move-forward-step]"
        )
    if args.turn_threshold_deg < 0.5 * args.navigation_turn_degrees:
        raise ValueError(
            "turn threshold must be at least half the discrete navigation turn "
            "quantum to prevent left/right limit cycles"
        )
    if (
        args.object_confirmations_required < 1
        or args.object_confirmation_radius <= 0
    ):
        raise ValueError("object confirmation settings must be positive")
    indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(selection)))
    )
    worker = MTU3DWorker(
        args, args.policy, args.output_root / "requests" / f"{args.policy}_{os.getpid()}"
    )
    provenance_path = args.output_root / f"provenance_{args.policy}_{os.getpid()}.json"
    write_json(
        provenance_path,
        {
            "protocol_schema": "nav3r-hm3d-objectnav-mtu3d-ggf/v16",
            "worker_ready": worker.ready,
            "selection_sha256": selection_payload["selection_sha256"],
            "policy": args.policy,
            "navigation_backbone_scope": (
                "official MTU3D stage2-fine-tune-ovon text-goal checkpoint"
            ),
            "official_goal_coordinates_passed_to_policy": False,
            "oracle_shortest_path_controller_used": True,
            "oracle_controller_scope": "snap and execute model-selected waypoint only",
            "follower_receives_goal_coordinates": False,
            "habitat_challenge_tag": "challenge-2023",
            "distance_to": "VIEW_POINTS",
            "success_distance_m": float(args.success_distance),
            "evaluation_uses_all_official_goal_viewpoints": True,
            "decision_schedule": "official MTU3D scan then waypoint arrival",
            "low_level_planner": "Habitat GreedyGeodesicFollower on navmesh",
            "frontier_source": "official MTU3D top_down_map + fog_of_war",
            "frontier_map_resolution": int(args.official_frontier_map_resolution),
            "frontier_area_threshold_m2": float(args.official_frontier_area_m2),
            "visibility_radius_m": float(args.official_visibility_radius_m),
            "maximum_goto_observation_views": int(args.official_max_goto_views),
            "stop_rule": "explicit STOP immediately after GGF reaches MTU3D object waypoint",
            "stop_uses_goal_coordinates": False,
            "initial_scan_steps": int(args.initial_scan_turns),
            "initial_scan_action": "TURN_LEFT",
            "initial_scan_turn_degrees": float(args.initial_scan_turn_degrees),
            "initial_scan_full_rotation_degrees": (
                float(args.initial_scan_turn_degrees) * int(args.initial_scan_turns)
            ),
            "navigation_turn_degrees": float(args.navigation_turn_degrees),
            "move_forward_step_m": float(args.move_forward_step),
            "sensor_resolution": [int(args.sensor_height), int(args.sensor_width)],
            "sensor_hfov_degrees": float(args.hfov_deg),
            "sensor_height_m": 1.31,
            "depth_range_m": [0.5, 5.0],
            "agent_height_m": 1.41,
            "agent_radius_m": 0.17,
            "allow_sliding": False,
            "minimum_forward_displacement_m": float(
                args.minimum_forward_displacement
            ),
            "collision_feedback_updates_occupancy": False,
            "initial_scan_uses_goal_category": False,
            "initial_scan_uses_goal_coordinates": False,
            "initial_scan_consumes_step_budget": True,
            "initial_scan_collects_multiview_rgbd": True,
            "initial_scan_builds_cumulative_point_cloud": True,
            "initial_scan_builds_native_mtu3d_3d_representation": True,
            "initial_scan_native_mtu3d_views": int(args.initial_scan_turns),
            "initial_scan_builds_zplusm_point_cloud": (
                args.policy == "nav3r_zplusm_mtu3d"
            ),
            "initial_scan_geometry_update_requests": max(
                0, int(args.initial_scan_turns - args.zplusm_reconstruction_window + 1)
            ) if args.policy == "nav3r_zplusm_mtu3d" else 0,
            "zplusm_reconstruction_window_views": int(
                args.zplusm_reconstruction_window
            ),
            "maximum_episode_actions_including_scan_and_stop": int(args.max_steps),
            "navigation_point_cloud_update_every_observation": (
                args.policy == "nav3r_zplusm_mtu3d"
            ),
            "scan_before_every_decision": True,
            "training_cache_collection": args.training_cache_root is not None,
            "training_collection_role": (
                str(args.training_collection_role)
                if args.training_cache_root is not None
                else None
            ),
            "training_cache_root": (
                str(args.training_cache_root.resolve())
                if args.training_cache_root is not None
                else None
            ),
            "heldout_selection": (
                str(args.heldout_selection.resolve())
                if args.heldout_selection is not None
                else None
            ),
            "heldout_selection_sha256": args.heldout_selection_sha256,
            "heldout_scene_overlap_count": args.heldout_scene_overlap_count,
            "heldout_identity_overlap_count": (
                args.heldout_identity_overlap_count
            ),
            "teacher_label_output": (
                str(args.teacher_label_output.resolve())
                if args.teacher_label_output is not None
                else None
            ),
            "collector_rollout_policy": (
                "frozen_mtu3d_baseline"
                if args.collector_baseline_policy
                else None
            ),
            "teacher_object_distance_m": float(
                args.teacher_object_distance_m
            ),
            "teacher_coordinates_used_for_control": False,
            "teacher_computed_after_policy_decision": bool(
                args.training_cache_root is not None
            ),
        },
    )
    record_path = args.output_root / f"records_{args.policy}_{os.getpid()}.jsonl"
    try:
        for index in indices:
            record = run_episode_ggf(
                args=args,
                selected=selection[index],
                policy=args.policy,
                worker=worker,
                video_root=args.output_root / "videos",
            )
            append_jsonl(record_path, record)
            print(
                json.dumps(
                    {
                        "index": index,
                        "policy": args.policy,
                        "success": record["success"],
                        "spl": record["spl"],
                        "final_dtg_m": record["final_dtg_m"],
                        "record": str(record_path),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    finally:
        worker.close()


if __name__ == "__main__":
    main()
