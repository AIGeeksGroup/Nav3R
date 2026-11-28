"""Sensor-only mapping and local control for the MTU3D ObjectNav A/B test.

The helpers in this module never receive Habitat goal positions or a navmesh.
Official goal viewpoints are intentionally kept in the evaluator process and
are used only after an action has been executed to compute metrics.
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
from typing import Any, Iterable

import numpy as np


OBJECTNAV_CATEGORY_PROMPTS = {
    "bed": "bed",
    "chair": "chair",
    "plant": "plant",
    "sofa": "sofa",
    "toilet": "toilet",
    "tv_monitor": "tv_monitor",
}


FAILED_OBJECT_WAYPOINT_RECOVERY_REASONS = frozenset(
    {
        "repeated_collision",
        "no_progress",
        "alternating_turns",
        "waypoint_action_budget",
        # Habitat's low-level executor can reject a model-selected object
        # waypoint even after it has been snapped to the current island.  A
        # repeated re-query otherwise selects that same semantic object and
        # produces a turn/redecision storm.  Treat executability failure like
        # the other task-agnostic waypoint failures and fall back to MTU3D's
        # own highest-ranked RGB-D frontier.  This uses neither task-goal
        # coordinates nor navmesh ranking between semantic candidates.
        "greedy_geodesic_follower_failure",
    }
)


def should_recover_failed_object_waypoint(
    *, was_object_target: bool, redecision_reason: str | None
) -> bool:
    """Return whether MTU3D's own frontier fallback should replace an object.

    The predicate is deliberately independent of ObjectNav goal coordinates,
    labels, success, and distance-to-goal.  It only consumes the previous
    model target type and a low-level execution failure reason.
    """

    return bool(
        was_object_target
        and redecision_reason in FAILED_OBJECT_WAYPOINT_RECOVERY_REASONS
    )


def objectnav_category_prompt(category: str) -> str:
    """Return the official episode category exactly as MTU3D consumes it."""

    key = str(category).strip().lower()
    if key not in OBJECTNAV_CATEGORY_PROMPTS:
        raise ValueError(f"unsupported HM3D ObjectNav-v2 category: {category!r}")
    return OBJECTNAV_CATEGORY_PROMPTS[key]


def select_objectnav_teacher_candidate(
    *,
    candidate_real_object_mask: Iterable[bool],
    candidate_goal_geodesic_m: Iterable[float],
    object_positive_distance_m: float,
) -> dict[str, Any] | None:
    """Select a train-only teacher after the baseline policy has decided."""

    real = [bool(value) for value in candidate_real_object_mask]
    distances = [float(value) for value in candidate_goal_geodesic_m]
    if len(real) != len(distances):
        raise ValueError("candidate masks and geodesic distances must align")
    if object_positive_distance_m <= 0:
        raise ValueError("object teacher distance must be positive")
    object_candidates = [
        (distance, index)
        for index, (is_real, distance) in enumerate(zip(real, distances))
        if is_real
        and math.isfinite(distance)
        and distance <= object_positive_distance_m
    ]
    if object_candidates:
        object_candidates.sort()
        distance, index = object_candidates[0]
        return {
            "target_candidate_index": int(index),
            "target_candidate_indices": [
                int(candidate_index)
                for _, candidate_index in object_candidates
            ],
            "target_positive_count": len(object_candidates),
            "decision_label": 1,
            "target_kind": "object_within_fixed_goal_viewpoint_distance",
            "target_geodesic_m": float(distance),
        }
    frontier_candidates = [
        (distance, index)
        for index, (is_real, distance) in enumerate(zip(real, distances))
        if not is_real and math.isfinite(distance)
    ]
    if not frontier_candidates:
        return None
    distance, index = min(frontier_candidates)
    return {
        "target_candidate_index": int(index),
        "target_candidate_indices": [int(index)],
        "target_positive_count": 1,
        "decision_label": 0,
        "target_kind": "reachable_frontier_minimum_goal_geodesic",
        "target_geodesic_m": float(distance),
    }


def model_ranked_frontier_fallback(
    frontiers_world: np.ndarray,
    decision_details: dict[str, Any],
) -> dict[str, Any] | None:
    """Recover the model's highest-ranked frontier from an object decision.

    MTU3D scores object candidates followed by the sensor-derived frontier
    candidates in one grounding vector.  When a committed object waypoint is
    unreachable by the RGB-D occupancy controller, this lets the controller
    explore the model's own best alternative without using a navmesh or any
    official goal coordinate.
    """

    frontiers = np.asarray(frontiers_world, dtype=np.float32).reshape(-1, 3)
    if len(frontiers) == 0:
        return None
    object_count = int(decision_details.get("object_candidate_count", -1))
    frontier_count = int(decision_details.get("frontier_candidate_count", -1))
    logits = np.asarray(decision_details.get("ground_logits", []), dtype=np.float32)
    if (
        object_count < 0
        or frontier_count != len(frontiers)
        or logits.ndim != 1
        or len(logits) < object_count + frontier_count
    ):
        return None
    frontier_logits = logits[object_count : object_count + frontier_count]
    if len(frontier_logits) == 0 or not np.isfinite(frontier_logits).any():
        return None
    ranked = np.where(np.isfinite(frontier_logits), frontier_logits, -np.inf)
    index = int(np.argmax(ranked))
    return {
        "target_world": frontiers[index].copy(),
        "frontier_index": index,
        "ground_logit": float(frontier_logits[index]),
    }


def recyclable_unvisited_frontiers(
    raw_frontiers_world: np.ndarray,
    visited_frontiers_world: list[np.ndarray],
    *,
    visited_radius_m: float,
) -> dict[str, Any]:
    """Filter visited RGB-D frontiers and recycle the pool when exhausted."""

    if visited_radius_m <= 0:
        raise ValueError("visited_radius_m must be positive")
    raw = np.asarray(raw_frontiers_world, dtype=np.float32).reshape(-1, 3)
    if len(raw) == 0 or not visited_frontiers_world:
        return {"frontiers_world": raw.copy(), "memory_reset": False}
    visited = [np.asarray(item, dtype=np.float32).reshape(3) for item in visited_frontiers_world]
    filtered = np.asarray(
        [
            frontier
            for frontier in raw
            if min(
                float(np.linalg.norm(frontier[[0, 2]] - item[[0, 2]]))
                for item in visited
            )
            > float(visited_radius_m)
        ],
        dtype=np.float32,
    ).reshape(-1, 3)
    if len(filtered):
        return {"frontiers_world": filtered, "memory_reset": False}
    # A permanent empty set forces MTU3D to choose an object even after that
    # object has repeatedly failed.  Start a new exploration cycle instead.
    return {"frontiers_world": raw.copy(), "memory_reset": True}


def official_objectnav_metrics(
    *,
    initial_dtg_m: float,
    final_dtg_m: float,
    path_length_m: float,
    stop_called: bool,
    success_distance_m: float = 0.10,
) -> dict[str, float]:
    """Match Habitat challenge-2023 Success, SPL and SoftSPL equations."""

    initial = float(initial_dtg_m)
    final = float(final_dtg_m)
    path_length = float(path_length_m)
    success_distance = float(success_distance_m)
    if not all(math.isfinite(value) for value in (initial, final, path_length)):
        raise ValueError("ObjectNav metric inputs must be finite")
    if initial < 0 or final < 0 or path_length < 0 or success_distance <= 0:
        raise ValueError("ObjectNav distances must be non-negative")
    success = float(bool(stop_called) and final < success_distance)
    efficiency = initial / max(initial, path_length, 1.0e-8)
    soft_success = max(0.0, 1.0 - final / max(initial, 1.0e-8))
    return {
        "success": success,
        "spl": success * efficiency,
        "soft_spl": soft_success * efficiency,
    }


def mtu3d_objectnav_metrics(
    *,
    initial_dtg_m: float,
    final_dtg_m: float,
    path_length_m: float,
    success_distance_m: float = 0.25,
) -> dict[str, float]:
    """Match MTU3D ``hm3d-online/ovon-nav.py`` SR/SPL exactly.

    Unlike Habitat's Success measure, the released MTU3D evaluation checks the
    final geodesic distance with ``<= 0.25`` and does not require STOP.
    """

    initial = float(initial_dtg_m)
    final = float(final_dtg_m)
    path_length = float(path_length_m)
    success_distance = float(success_distance_m)
    if not all(math.isfinite(value) for value in (initial, final, path_length)):
        raise ValueError("MTU3D ObjectNav metric inputs must be finite")
    if initial < 0 or final < 0 or path_length < 0 or success_distance <= 0:
        raise ValueError("MTU3D ObjectNav distances must be non-negative")
    success = float(final <= success_distance)
    efficiency = initial / max(initial, path_length, 1.0e-8)
    return {"success": success, "spl": success * efficiency}


def fixed_initial_scan_actions(turn_count: int) -> tuple[str, ...]:
    """Return a target-independent in-place scan made only of left turns."""
    if turn_count < 0:
        raise ValueError("turn_count must be non-negative")
    return ("TURN_LEFT",) * int(turn_count)


@dataclass(frozen=True)
class OccupancyConfig:
    resolution_m: float = 0.20
    ray_stride_px: int = 12
    ray_step_m: float = 0.20
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 5.0
    obstacle_min_height_m: float = 0.10
    obstacle_max_height_m: float = 1.60
    frontier_min_distance_m: float = 0.75
    frontier_max_distance_m: float = 4.00
    frontier_spacing_m: float = 0.80
    maximum_frontiers: int = 12

    def validate(self) -> None:
        if self.resolution_m <= 0 or self.ray_step_m <= 0:
            raise ValueError("map resolution and ray step must be positive")
        if self.ray_stride_px < 1:
            raise ValueError("ray_stride_px must be positive")
        if not 0 <= self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("depth bounds are invalid")
        if self.maximum_frontiers < 1:
            raise ValueError("maximum_frontiers must be positive")


def _grid_key(point_xz: np.ndarray, resolution_m: float) -> tuple[int, int]:
    values = np.floor(np.asarray(point_xz, dtype=np.float64) / resolution_m)
    return int(values[0]), int(values[1])


def _grid_center(key: tuple[int, int], resolution_m: float) -> np.ndarray:
    return (np.asarray(key, dtype=np.float32) + 0.5) * float(resolution_m)


def camera_point_from_z_depth(
    u: float,
    v: float,
    depth_m: float,
    *,
    width: int,
    height: int,
    hfov_deg: float,
) -> np.ndarray:
    """Unproject a Habitat pinhole z-depth sample into OpenGL camera XYZ."""

    if width < 2 or height < 2 or depth_m < 0:
        raise ValueError("invalid image dimensions or depth")
    tan_half_hfov = math.tan(math.radians(float(hfov_deg)) * 0.5)
    normalized_u = 2.0 * float(u) / float(width - 1) - 1.0
    normalized_v = 1.0 - 2.0 * float(v) / float(height - 1)
    return np.asarray(
        [
            normalized_u * tan_half_hfov * float(depth_m),
            normalized_v * tan_half_hfov * float(height) / float(width) * float(depth_m),
            -float(depth_m),
        ],
        dtype=np.float32,
    )


class SensorOccupancyMap:
    """Cumulative free/occupied grid built only from online RGB-D poses."""

    def __init__(self, config: OccupancyConfig | None = None) -> None:
        self.config = config or OccupancyConfig()
        self.config.validate()
        self.free: set[tuple[int, int]] = set()
        self.occupied: set[tuple[int, int]] = set()
        self.update_count = 0

    def update(
        self,
        depth_m: np.ndarray,
        sensor_pose_c2w_opengl: np.ndarray,
        *,
        hfov_deg: float,
        agent_floor_y: float,
    ) -> dict[str, int]:
        depth = np.asarray(depth_m, dtype=np.float32).squeeze()
        pose = np.asarray(sensor_pose_c2w_opengl, dtype=np.float32)
        if depth.ndim != 2 or pose.shape != (4, 4):
            raise ValueError(f"invalid depth/pose shapes: {depth.shape}, {pose.shape}")
        height, width = depth.shape
        stride = self.config.ray_stride_px
        vv, uu = np.meshgrid(
            np.arange(stride // 2, height, stride),
            np.arange(stride // 2, width, stride),
            indexing="ij",
        )
        values = depth[vv, uu]
        valid = (
            np.isfinite(values)
            & (values >= self.config.minimum_depth_m)
            & (values <= self.config.maximum_depth_m)
        )
        origin = pose[:3, 3]
        free_before = len(self.free)
        occupied_before = len(self.occupied)
        for u, v, distance in zip(uu[valid], vv[valid], values[valid]):
            camera_endpoint = camera_point_from_z_depth(
                float(u),
                float(v),
                float(distance),
                width=width,
                height=height,
                hfov_deg=hfov_deg,
            )
            world_endpoint = origin + pose[:3, :3] @ camera_endpoint
            world_ray = world_endpoint - origin
            horizontal_distance = float(np.linalg.norm(world_ray[[0, 2]]))
            free_limit = max(horizontal_distance - self.config.ray_step_m, 0.0)
            if free_limit > 0:
                ray_distances = np.arange(
                    self.config.ray_step_m,
                    free_limit + 1e-6,
                    self.config.ray_step_m,
                )
                for ray_distance in ray_distances:
                    point = origin + world_ray * (
                        float(ray_distance) / max(horizontal_distance, 1.0e-8)
                    )
                    self.free.add(
                        _grid_key(point[[0, 2]], self.config.resolution_m)
                    )
            if float(distance) < self.config.maximum_depth_m - 0.05:
                relative_height = float(world_endpoint[1] - agent_floor_y)
                if (
                    self.config.obstacle_min_height_m
                    <= relative_height
                    <= self.config.obstacle_max_height_m
                ):
                    key = _grid_key(
                        world_endpoint[[0, 2]], self.config.resolution_m
                    )
                    self.occupied.add(key)
        self.free.difference_update(self.occupied)
        self.update_count += 1
        return {
            "new_free_cells": len(self.free) - free_before,
            "new_occupied_cells": len(self.occupied) - occupied_before,
            "free_cells": len(self.free),
            "occupied_cells": len(self.occupied),
        }

    def mark_collision(
        self,
        agent_position: np.ndarray,
        agent_rotation_matrix: np.ndarray,
        *,
        attempted_forward_distance_m: float = 0.25,
    ) -> dict[str, Any]:
        """Fuse a failed forward action into the online occupancy map."""

        position = np.asarray(agent_position, dtype=np.float32)
        rotation = np.asarray(agent_rotation_matrix, dtype=np.float32)
        if position.shape != (3,) or rotation.shape != (3, 3):
            raise ValueError("collision feedback requires XYZ and 3x3 rotation")
        if attempted_forward_distance_m <= 0:
            raise ValueError("attempted forward distance must be positive")
        forward = rotation @ np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
        obstacle = position + forward * float(attempted_forward_distance_m)
        key = _grid_key(obstacle[[0, 2]], self.config.resolution_m)
        was_occupied = key in self.occupied
        self.occupied.add(key)
        self.free.discard(key)
        return {
            "collision_cell": [int(key[0]), int(key[1])],
            "collision_point_world": obstacle.astype(float).tolist(),
            "new_occupied_cell": not was_occupied,
            "free_cells": len(self.free),
            "occupied_cells": len(self.occupied),
            "uses_navmesh": False,
        }

    def frontiers(
        self,
        agent_position: np.ndarray,
        sensor_pose_c2w_opengl: np.ndarray,
    ) -> np.ndarray:
        """Return clustered free/unknown boundaries as Habitat world XYZ."""

        position = np.asarray(agent_position, dtype=np.float32)
        pose = np.asarray(sensor_pose_c2w_opengl, dtype=np.float32)
        candidates: list[tuple[float, tuple[int, int]]] = []
        neighbours = (
            (-1, -1), (-1, 0), (-1, 1), (0, -1),
            (0, 1), (1, -1), (1, 0), (1, 1),
        )
        known = self.free | self.occupied
        for key in self.free:
            center = _grid_center(key, self.config.resolution_m)
            distance = float(np.linalg.norm(center - position[[0, 2]]))
            if not (
                self.config.frontier_min_distance_m
                <= distance
                <= self.config.frontier_max_distance_m
            ):
                continue
            unknown_count = sum(
                (key[0] + dx, key[1] + dz) not in known
                for dx, dz in neighbours
            )
            if unknown_count:
                candidates.append((unknown_count - 0.05 * distance, key))
        candidates.sort(key=lambda item: (-item[0], item[1]))
        selected: list[np.ndarray] = []
        for _, key in candidates:
            center = _grid_center(key, self.config.resolution_m)
            if any(
                np.linalg.norm(center - other[[0, 2]])
                < self.config.frontier_spacing_m
                for other in selected
            ):
                continue
            selected.append(np.asarray([center[0], position[1], center[1]]))
            if len(selected) >= self.config.maximum_frontiers:
                break
        if not selected:
            # Before enough rays exist to form a boundary, expose three
            # short sensor-frame exploration waypoints. They depend only on
            # the observed pose, never on a Habitat map or task goal.
            for camera_direction in (
                np.asarray([0.0, 0.0, -1.0]),
                np.asarray([-0.7, 0.0, -0.7]),
                np.asarray([0.7, 0.0, -0.7]),
            ):
                world = pose[:3, 3] + pose[:3, :3] @ camera_direction * 1.5
                world[1] = position[1]
                selected.append(world.astype(np.float32))
        return np.stack(selected).astype(np.float32)

    def navigation_subgoal(
        self,
        agent_position: np.ndarray,
        target_world: np.ndarray,
        *,
        lookahead_m: float = 0.60,
        obstacle_inflation_cells: int = 1,
        maximum_target_snap_m: float = 1.25,
        maximum_expansions: int = 50_000,
    ) -> dict[str, Any]:
        """Plan a short waypoint through RGB-D observed free space only.

        This is deliberately not a Habitat/navmesh planner.  The terminal cell
        is the observed-free cell closest to the model waypoint and A* may only
        traverse cells accumulated from online depth rays.
        """

        position = np.asarray(agent_position, dtype=np.float32)
        target = np.asarray(target_world, dtype=np.float32)
        if position.shape != (3,) or target.shape != (3,):
            raise ValueError("agent_position and target_world must be XYZ vectors")
        if lookahead_m <= 0 or maximum_target_snap_m <= 0:
            raise ValueError("planner distances must be positive")

        inflated = set(self.occupied)
        radius = max(int(obstacle_inflation_cells), 0)
        if radius:
            for cell_x, cell_z in self.occupied:
                for dx in range(-radius, radius + 1):
                    for dz in range(-radius, radius + 1):
                        inflated.add((cell_x + dx, cell_z + dz))
        traversable = self.free - inflated
        requested_start = _grid_key(position[[0, 2]], self.config.resolution_m)
        requested_target = _grid_key(target[[0, 2]], self.config.resolution_m)

        def nearest_key(
            requested: tuple[int, int],
            world_xz: np.ndarray,
            *,
            maximum_distance_m: float,
        ) -> tuple[int, int] | None:
            if requested in traversable:
                return requested
            best: tuple[float, tuple[int, int]] | None = None
            for key in traversable:
                distance = float(
                    np.linalg.norm(
                        _grid_center(key, self.config.resolution_m) - world_xz
                    )
                )
                if distance > maximum_distance_m:
                    continue
                candidate = (distance, key)
                if best is None or candidate < best:
                    best = candidate
            return None if best is None else best[1]

        start_key = nearest_key(
            requested_start,
            position[[0, 2]],
            maximum_distance_m=max(0.60, 3 * self.config.resolution_m),
        )
        target_key = nearest_key(
            requested_target,
            target[[0, 2]],
            maximum_distance_m=maximum_target_snap_m,
        )
        if start_key is None:
            # Never fall back to driving directly at an unverified waypoint.
            # Rotating in place grows the RGB-D map without crossing unknown
            # or occupied space; the runner replans after every such turn.
            return {
                "subgoal_world": position.copy(),
                "terminal_world": position.copy(),
                "path_cell_count": 1,
                "path_length_m": 0.0,
                "target_snap_m": float(
                    np.linalg.norm(target[[0, 2]] - position[[0, 2]])
                ),
                "status": "rotate_in_place_no_observed_free_start",
                "uses_navmesh": False,
            }

        neighbours = (
            (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
            (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
            (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
        )
        queue: list[tuple[float, float, tuple[int, int]]] = []
        heapq.heappush(queue, (0.0, 0.0, start_key))
        parent: dict[tuple[int, int], tuple[int, int]] = {}
        cost = {start_key: 0.0}
        expansions = 0
        search_target = target_key if target_key is not None else requested_target
        found = target_key is not None and start_key == target_key
        while queue and not found and expansions < int(maximum_expansions):
            _, current_cost, current = heapq.heappop(queue)
            if current_cost > cost.get(current, float("inf")) + 1.0e-8:
                continue
            expansions += 1
            for dx, dz, step_cost in neighbours:
                nxt = (current[0] + dx, current[1] + dz)
                if nxt not in traversable:
                    continue
                if dx and dz:
                    # Do not cut diagonally between two occupied/unknown cells.
                    if (
                        (current[0] + dx, current[1]) not in traversable
                        or (current[0], current[1] + dz) not in traversable
                    ):
                        continue
                candidate_cost = current_cost + step_cost
                if candidate_cost >= cost.get(nxt, float("inf")):
                    continue
                cost[nxt] = candidate_cost
                parent[nxt] = current
                heuristic = math.hypot(
                    search_target[0] - nxt[0], search_target[1] - nxt[1]
                )
                heapq.heappush(
                    queue, (candidate_cost + heuristic, candidate_cost, nxt)
                )
                if target_key is not None and nxt == target_key:
                    found = True
                    break

        if found:
            terminal_key = target_key
            status = "observed_free_astar"
        else:
            # If inflation or an incomplete online map disconnects the model
            # waypoint, stay inside the start's observed-free component and
            # make the safest available progress toward it.  The old direct
            # fallback caused hundreds of collisions against the same wall.
            terminal_key = min(
                cost,
                key=lambda key: (
                    float(
                        np.linalg.norm(
                            _grid_center(key, self.config.resolution_m)
                            - target[[0, 2]]
                        )
                    ),
                    -float(cost[key]),
                    key,
                ),
            )
            status = (
                "observed_free_astar_partial_missing_target_endpoint"
                if target_key is None
                else "observed_free_astar_partial_disconnected"
            )

        path = [terminal_key]
        while path[-1] != start_key:
            path.append(parent[path[-1]])
        path.reverse()
        path_centers = [
            _grid_center(key, self.config.resolution_m) for key in path
        ]
        subgoal_xz = path_centers[-1]
        for center in path_centers[1:]:
            if float(np.linalg.norm(center - position[[0, 2]])) >= lookahead_m:
                subgoal_xz = center
                break
        terminal_xz = path_centers[-1]
        path_length = 0.0
        previous = position[[0, 2]]
        for center in path_centers[1:]:
            path_length += float(np.linalg.norm(center - previous))
            previous = center
        subgoal = np.asarray([subgoal_xz[0], position[1], subgoal_xz[1]], dtype=np.float32)
        terminal = np.asarray([terminal_xz[0], position[1], terminal_xz[1]], dtype=np.float32)
        return {
            "subgoal_world": subgoal,
            "terminal_world": terminal,
            "path_cell_count": len(path),
            "path_length_m": path_length,
            "target_snap_m": float(np.linalg.norm(terminal_xz - target[[0, 2]])),
            "status": status,
            "uses_navmesh": False,
        }


def waypoint_redecision_reason(
    *,
    has_target: bool,
    is_object_target: bool,
    target_distance_m: float,
    actions_since_decision: int,
    consecutive_collisions: int,
    nonprogress_actions: int,
    alternating_turn_actions: int,
    frontier_reached_distance_m: float = 0.50,
    maximum_waypoint_actions: int = 40,
    maximum_consecutive_collisions: int = 2,
    maximum_nonprogress_actions: int = 12,
    maximum_alternating_turn_actions: int = 6,
) -> str | None:
    """Return a sensor/controller-only reason to abandon a committed waypoint."""

    if not has_target:
        return "no_target"
    if not is_object_target and target_distance_m <= frontier_reached_distance_m:
        return "frontier_reached"
    if consecutive_collisions >= maximum_consecutive_collisions:
        return "repeated_collision"
    if nonprogress_actions >= maximum_nonprogress_actions:
        return "no_progress"
    if alternating_turn_actions >= maximum_alternating_turn_actions:
        return "alternating_turns"
    if actions_since_decision >= maximum_waypoint_actions:
        return "waypoint_action_budget"
    return None


def depth_clearance(depth_m: np.ndarray) -> dict[str, float]:
    depth = np.asarray(depth_m, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise ValueError(f"expected HW depth, got {depth.shape}")
    height, width = depth.shape
    y0, y1 = height // 3, max(2 * height // 3, height // 3 + 1)
    regions = {
        "left": depth[y0:y1, : max(width // 3, 1)],
        "center": depth[y0:y1, width // 3 : max(2 * width // 3, width // 3 + 1)],
        "right": depth[y0:y1, 2 * width // 3 :],
    }
    result: dict[str, float] = {}
    for name, values in regions.items():
        valid = values[np.isfinite(values) & (values > 0.05)]
        result[name] = float(np.percentile(valid, 15.0)) if len(valid) else 0.0
    return result


def frontier_terminal_escape_action(
    depth_m: np.ndarray,
    *,
    terminal_turns: int,
    maximum_terminal_turns: int = 6,
    forward_clearance_m: float = 0.45,
) -> dict[str, Any]:
    """Use only current depth to escape a zero-length frontier terminal."""

    if terminal_turns < 0 or maximum_terminal_turns < 1:
        raise ValueError("frontier terminal turn counts are invalid")
    if forward_clearance_m <= 0:
        raise ValueError("forward_clearance_m must be positive")
    clearance = depth_clearance(depth_m)
    escape_forward = bool(
        terminal_turns >= maximum_terminal_turns
        and clearance["center"] >= float(forward_clearance_m)
    )
    action = (
        "MOVE_FORWARD"
        if escape_forward
        else (
            "TURN_LEFT"
            if clearance["left"] >= clearance["right"]
            else "TURN_RIGHT"
        )
    )
    return {
        "action": action,
        "escape_forward": escape_forward,
        "clearance_m": clearance,
    }


def waypoint_action(
    *,
    agent_position: np.ndarray,
    agent_rotation_matrix: np.ndarray,
    target_world: np.ndarray,
    depth_m: np.ndarray,
    is_object_target: bool,
    object_stop_distance_m: float = 0.75,
    turn_threshold_deg: float = 15.0,
    forward_clearance_m: float = 0.35,
    minimum_forward_target_distance_m: float = 0.20,
) -> dict[str, Any]:
    """Convert a model-selected waypoint to one local discrete action."""

    position = np.asarray(agent_position, dtype=np.float32)
    rotation = np.asarray(agent_rotation_matrix, dtype=np.float32)
    target = np.asarray(target_world, dtype=np.float32)
    delta = target - position
    planar = delta[[0, 2]]
    distance = float(np.linalg.norm(planar))
    if is_object_target and distance <= float(object_stop_distance_m):
        return {"action": "STOP", "distance_m": distance, "bearing_deg": 0.0}
    forward = rotation @ np.asarray([0.0, 0.0, -1.0], dtype=np.float32)
    right = rotation @ np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
    forward_planar = forward[[0, 2]]
    right_planar = right[[0, 2]]
    forward_score = float(np.dot(planar, forward_planar))
    right_score = float(np.dot(planar, right_planar))
    bearing = math.degrees(math.atan2(right_score, forward_score))
    clearance = depth_clearance(depth_m)
    if not is_object_target and distance <= float(minimum_forward_target_distance_m):
        # A zero-length/partial A* endpoint means "observe and replan", not
        # permission to drive blindly through unknown space.
        action = "TURN_LEFT"
    elif abs(bearing) > float(turn_threshold_deg):
        action = "TURN_RIGHT" if bearing > 0 else "TURN_LEFT"
    elif clearance["center"] < float(forward_clearance_m):
        action = "TURN_LEFT" if clearance["left"] >= clearance["right"] else "TURN_RIGHT"
    else:
        action = "MOVE_FORWARD"
    return {
        "action": action,
        "distance_m": distance,
        "bearing_deg": float(bearing),
        "clearance_m": clearance,
    }
