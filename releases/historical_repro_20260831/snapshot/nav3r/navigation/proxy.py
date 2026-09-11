from __future__ import annotations

import heapq
import math
from collections import deque
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


GridCell = Tuple[int, int]


def navigation_points_from_artifact(
    data: dict,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Select the metric point pair used by the navigation proxy.

    New reconstruction artifacts expose the exact metric point clouds scored by
    the evaluator.  Prefer those directly: applying a second Sim(3) alignment
    would erase the scale/pose improvements that navigation is meant to test.
    Legacy artifacts fall back to their raw clouds and use the camera trajectory
    that actually assembled the geometry when it is available.
    """
    if "masks_all" not in data:
        raise ValueError("Navigation artifact is missing masks_all")
    mask = np.asarray(data["masks_all"]).astype(bool)
    if "metric_pts_all" in data and "metric_pts_gt_all" in data:
        pred = np.asarray(data["metric_pts_all"])[mask].reshape(-1, 3)
        target = np.asarray(data["metric_pts_gt_all"])[mask].reshape(-1, 3)
        return pred, target, {
            "metric_geometry_used": True,
            "trajectory_sim3_aligned": False,
            "trajectory_alignment_source": None,
        }

    required = {"pts_all", "pts_gt_all"}
    missing = sorted(required - set(data))
    if missing:
        raise ValueError(f"Missing artifact arrays {missing}")
    pred = np.asarray(data["pts_all"])[mask].reshape(-1, 3)
    target = np.asarray(data["pts_gt_all"])[mask].reshape(-1, 3)
    alignment_source = None
    if "camera_poses_c2w" in data:
        if "geometry_camera_poses_c2w" in data:
            alignment_source = "geometry_camera_poses_c2w"
        elif "predicted_camera_poses_c2w" in data:
            alignment_source = "predicted_camera_poses_c2w"
    if alignment_source is not None:
        pred = align_points_from_trajectories(
            pred,
            np.asarray(data[alignment_source]),
            np.asarray(data["camera_poses_c2w"]),
        )
    return pred, target, {
        "metric_geometry_used": False,
        "trajectory_sim3_aligned": alignment_source is not None,
        "trajectory_alignment_source": alignment_source,
    }


def align_points_from_trajectories(
    points: np.ndarray,
    source_poses_c2w: np.ndarray,
    target_poses_c2w: np.ndarray,
) -> np.ndarray:
    """Resolve the reconstruction's arbitrary global Sim(3) gauge for evaluation."""
    source = np.asarray(source_poses_c2w, dtype=np.float64)[:, :3, 3]
    target = np.asarray(target_poses_c2w, dtype=np.float64)[:, :3, 3]
    if source.shape != target.shape or source.shape[0] < 2:
        raise ValueError("Source/target trajectories must have matching length >= 2")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    src_centered = source - source_mean
    tgt_centered = target - target_mean
    covariance = tgt_centered.T @ src_centered / len(source)
    u, singular_values, vt = np.linalg.svd(covariance)
    correction = np.eye(3)
    if np.linalg.det(u @ vt) < 0:
        correction[-1, -1] = -1
    rotation = u @ correction @ vt
    source_variance = np.mean(np.sum(src_centered**2, axis=1))
    scale = float(
        np.sum(singular_values * np.diag(correction))
        / max(source_variance, 1e-12)
    )
    translation = target_mean - scale * (rotation @ source_mean)
    return (scale * (rotation @ np.asarray(points, dtype=np.float64).T)).T + translation


def _disk_offsets(radius_cells: int) -> List[GridCell]:
    return [
        (dy, dx)
        for dy in range(-radius_cells, radius_cells + 1)
        for dx in range(-radius_cells, radius_cells + 1)
        if dx * dx + dy * dy <= radius_cells * radius_cells
    ]


def dilate_mask(mask: np.ndarray, radius_cells: int) -> np.ndarray:
    if radius_cells <= 0:
        return mask.copy()
    output = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    for dy, dx in _disk_offsets(radius_cells):
        src_y0, src_y1 = max(0, -dy), min(height, height - dy)
        src_x0, src_x1 = max(0, -dx), min(width, width - dx)
        output[src_y0 + dy : src_y1 + dy, src_x0 + dx : src_x1 + dx] |= mask[
            src_y0:src_y1, src_x0:src_x1
        ]
    return output


def estimate_floor_y(points: np.ndarray) -> float:
    finite = points[np.isfinite(points).all(axis=1)]
    if len(finite) < 100:
        raise ValueError("At least 100 finite points are required to estimate a floor")
    # HM3D uses a down-positive vertical axis in the exported world frame.
    # A high percentile is more robust than max(y), which is sensitive to outliers.
    return float(np.percentile(finite[:, 1], 98.0))


def point_cloud_to_grid(
    points: np.ndarray,
    *,
    bounds_xz: Tuple[float, float, float, float],
    resolution: float,
    floor_y: Optional[float] = None,
    floor_tolerance: float = 0.18,
    obstacle_height: float = 1.5,
    obstacle_floor_clearance: float = 0.20,
    agent_radius: float = 0.20,
) -> Tuple[np.ndarray, np.ndarray, float]:
    if resolution <= 0:
        raise ValueError("resolution must be positive")
    x_min, x_max, z_min, z_max = bounds_xz
    width = max(1, int(math.ceil((x_max - x_min) / resolution)))
    height = max(1, int(math.ceil((z_max - z_min) / resolution)))
    finite = points[np.isfinite(points).all(axis=1)]
    if floor_y is None:
        floor_y = estimate_floor_y(finite)

    x_idx = np.floor((finite[:, 0] - x_min) / resolution).astype(np.int64)
    z_idx = np.floor((finite[:, 2] - z_min) / resolution).astype(np.int64)
    inside = (x_idx >= 0) & (x_idx < width) & (z_idx >= 0) & (z_idx < height)
    finite, x_idx, z_idx = finite[inside], x_idx[inside], z_idx[inside]

    ground = np.abs(finite[:, 1] - floor_y) <= floor_tolerance
    obstacle = (
        (finite[:, 1] <= floor_y - obstacle_floor_clearance)
        & (finite[:, 1] >= floor_y - obstacle_height)
    )
    ground_count = np.zeros((height, width), dtype=np.int32)
    obstacle_count = np.zeros((height, width), dtype=np.int32)
    np.add.at(ground_count, (z_idx[ground], x_idx[ground]), 1)
    np.add.at(obstacle_count, (z_idx[obstacle], x_idx[obstacle]), 1)
    obstacle_mask = obstacle_count > 0
    obstacle_mask = dilate_mask(
        obstacle_mask, int(math.ceil(agent_radius / resolution))
    )
    free_mask = (ground_count > 0) & ~obstacle_mask
    return free_mask, obstacle_mask, float(floor_y)


def largest_free_component(free_mask: np.ndarray) -> np.ndarray:
    visited = np.zeros_like(free_mask, dtype=bool)
    largest: List[GridCell] = []
    for start_y, start_x in zip(*np.nonzero(free_mask)):
        if visited[start_y, start_x]:
            continue
        queue = deque([(int(start_y), int(start_x))])
        visited[start_y, start_x] = True
        component: List[GridCell] = []
        while queue:
            y, x = queue.popleft()
            component.append((y, x))
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                ny, nx = y + dy, x + dx
                if (
                    0 <= ny < free_mask.shape[0]
                    and 0 <= nx < free_mask.shape[1]
                    and free_mask[ny, nx]
                    and not visited[ny, nx]
                ):
                    visited[ny, nx] = True
                    queue.append((ny, nx))
        if len(component) > len(largest):
            largest = component
    output = np.zeros_like(free_mask, dtype=bool)
    if largest:
        ys, xs = zip(*largest)
        output[np.asarray(ys), np.asarray(xs)] = True
    return output


def astar_path(free_mask: np.ndarray, start: GridCell, goal: GridCell) -> Optional[List[GridCell]]:
    if not free_mask[start] or not free_mask[goal]:
        return None
    frontier: List[Tuple[float, float, GridCell]] = [(0.0, 0.0, start)]
    came_from: Dict[GridCell, Optional[GridCell]] = {start: None}
    cost_so_far: Dict[GridCell, float] = {start: 0.0}
    moves = (
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    )
    while frontier:
        _, current_cost, current = heapq.heappop(frontier)
        if current == goal:
            break
        if current_cost > cost_so_far[current] + 1e-9:
            continue
        for dy, dx, step_cost in moves:
            neighbor = (current[0] + dy, current[1] + dx)
            if not (
                0 <= neighbor[0] < free_mask.shape[0]
                and 0 <= neighbor[1] < free_mask.shape[1]
                and free_mask[neighbor]
            ):
                continue
            new_cost = current_cost + step_cost
            if new_cost < cost_so_far.get(neighbor, float("inf")):
                cost_so_far[neighbor] = new_cost
                heuristic = math.hypot(goal[0] - neighbor[0], goal[1] - neighbor[1])
                heapq.heappush(frontier, (new_cost + heuristic, new_cost, neighbor))
                came_from[neighbor] = current
    if goal not in came_from:
        return None
    path: List[GridCell] = []
    current: Optional[GridCell] = goal
    while current is not None:
        path.append(current)
        current = came_from[current]
    return list(reversed(path))


def _path_length(path: Iterable[GridCell], resolution: float) -> float:
    cells = list(path)
    return resolution * sum(
        math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells, cells[1:])
    )


def _sample_episodes(
    gt_free: np.ndarray,
    *,
    count: int,
    min_distance_cells: float,
    seed: int,
) -> List[Tuple[GridCell, GridCell]]:
    cells = np.column_stack(np.nonzero(gt_free))
    if len(cells) < 2:
        return []
    rng = np.random.default_rng(seed)
    episodes: List[Tuple[GridCell, GridCell]] = []
    max_attempts = max(1000, count * 100)
    for _ in range(max_attempts):
        indices = rng.choice(len(cells), size=2, replace=False)
        start_arr, goal_arr = cells[indices[0]], cells[indices[1]]
        if np.linalg.norm(goal_arr - start_arr) < min_distance_cells:
            continue
        start = (int(start_arr[0]), int(start_arr[1]))
        goal = (int(goal_arr[0]), int(goal_arr[1]))
        if astar_path(gt_free, start, goal) is None:
            continue
        pair = (start, goal)
        if pair not in episodes:
            episodes.append(pair)
        if len(episodes) >= count:
            break
    return episodes


def evaluate_navigation_artifact(
    artifact_path: str | Path,
    *,
    resolution: float = 0.20,
    episodes: int = 20,
    min_goal_distance: float = 2.0,
    seed: int = 20260721,
) -> Dict[str, object]:
    data = np.load(str(artifact_path), allow_pickle=True).item()
    try:
        pred_points, gt_points, point_source = navigation_points_from_artifact(data)
    except ValueError as exc:
        raise ValueError(f"{exc}: {artifact_path}") from exc
    finite_gt = gt_points[np.isfinite(gt_points).all(axis=1)]
    x_min, x_max = np.percentile(finite_gt[:, 0], [1.0, 99.0])
    z_min, z_max = np.percentile(finite_gt[:, 2], [1.0, 99.0])
    margin = 0.4
    bounds = (x_min - margin, x_max + margin, z_min - margin, z_max + margin)

    gt_free, gt_obstacle, gt_floor = point_cloud_to_grid(
        gt_points, bounds_xz=bounds, resolution=resolution
    )
    pred_free, pred_obstacle, pred_floor = point_cloud_to_grid(
        pred_points, bounds_xz=bounds, resolution=resolution
    )
    gt_free = largest_free_component(gt_free)
    sampled = _sample_episodes(
        gt_free,
        count=episodes,
        min_distance_cells=min_goal_distance / resolution,
        seed=seed,
    )
    results = []
    for start, goal in sampled:
        gt_path = astar_path(gt_free, start, goal)
        pred_path = astar_path(pred_free, start, goal)
        assert gt_path is not None
        gt_length = _path_length(gt_path, resolution)
        collision = bool(
            pred_path is not None and any(not gt_free[cell] for cell in pred_path)
        )
        success = pred_path is not None and not collision
        pred_length = _path_length(pred_path, resolution) if pred_path else float("inf")
        spl = gt_length / max(gt_length, pred_length) if success else 0.0
        results.append(
            {
                "start": list(start),
                "goal": list(goal),
                "success": success,
                "collision": collision,
                "gt_length": gt_length,
                "pred_length": pred_length if math.isfinite(pred_length) else None,
                "spl": spl,
            }
        )

    union = np.logical_or(gt_free, pred_free).sum()
    free_iou = float(np.logical_and(gt_free, pred_free).sum() / max(int(union), 1))
    obstacle_tp = int(np.logical_and(gt_obstacle, pred_obstacle).sum())
    obstacle_precision = obstacle_tp / max(int(pred_obstacle.sum()), 1)
    obstacle_recall = obstacle_tp / max(int(gt_obstacle.sum()), 1)
    return {
        "artifact": str(artifact_path),
        **point_source,
        "resolution": resolution,
        "gt_floor_y": gt_floor,
        "pred_floor_y": pred_floor,
        "episodes_requested": episodes,
        "episodes_evaluated": len(results),
        "success_rate": float(np.mean([item["success"] for item in results])) if results else 0.0,
        "collision_rate": float(np.mean([item["collision"] for item in results])) if results else 0.0,
        "spl": float(np.mean([item["spl"] for item in results])) if results else 0.0,
        "free_space_iou": free_iou,
        "obstacle_precision": float(obstacle_precision),
        "obstacle_recall": float(obstacle_recall),
        "episodes": results,
    }
