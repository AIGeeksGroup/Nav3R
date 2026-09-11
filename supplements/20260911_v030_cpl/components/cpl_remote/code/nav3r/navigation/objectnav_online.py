"""Online RGB-D mapping and auditable ObjectNav action correction.

The helpers in this module deliberately avoid importing Habitat-Sim or CUDA
packages.  The remote evaluator can therefore unit-test geometry, metrics and
the no-goal-coordinate policy boundary before loading any model.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping

import numpy as np


OBJECTNAV_ACTIONS = ("STOP", "MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT")
ZPLUSM_NAVIGATION_UPDATE_SCHEDULES = (
    "every_observation",
    "defer_until_translation",
    "defer_commit_until_translation",
)


def zplusm_navigation_update_schedule(
    *,
    enabled: bool,
    mode: str,
    first_navigation_iteration: bool,
    history_views: int,
    reconstruction_window_views: int,
    preceding_action: str | None,
    preceding_displacement_m: float,
    minimum_translation_m: float,
) -> dict[str, Any]:
    """Decide whether the current RGB-D window should update ZPlusM.

    ZPlusM estimates geometry from a buffered multi-view window.  A primitive
    navigation turn adds a new view but no translational baseline, so
    ``defer_until_translation`` keeps that view in the buffer and waits until a
    subsequent successful forward motion before running reconstruction.  The
    decision uses only already executed actions and measured egomotion; it is
    independent of the ObjectNav target, labels and episode outcome.
    """

    if mode not in ZPLUSM_NAVIGATION_UPDATE_SCHEDULES:
        raise ValueError(f"unsupported ZPlusM navigation update schedule: {mode}")
    if history_views < 0 or reconstruction_window_views < 2:
        raise ValueError("history/window sizes are invalid")
    if not math.isfinite(preceding_displacement_m) or preceding_displacement_m < 0:
        raise ValueError("preceding displacement must be finite and non-negative")
    if not math.isfinite(minimum_translation_m) or minimum_translation_m <= 0:
        raise ValueError("minimum translation must be finite and positive")

    base = {
        "schema": "nav3r-zplusm-navigation-update-schedule/v1",
        "enabled": bool(enabled),
        "mode": mode,
        "preceding_action": preceding_action,
        "preceding_displacement_m": float(preceding_displacement_m),
        "minimum_translation_m": float(minimum_translation_m),
        "history_views": int(history_views),
        "reconstruction_window_views": int(reconstruction_window_views),
        "deferred_view_retained_in_history": True,
        "uses_goal_category": False,
        "uses_goal_coordinates": False,
        "uses_teacher_label": False,
        "uses_episode_outcome": False,
    }
    if not enabled:
        return {
            **base,
            "request_update": False,
            "commit_point_map": False,
            "reason": "point_arm_disabled",
        }
    if first_navigation_iteration:
        return {
            **base,
            "request_update": False,
            "commit_point_map": False,
            "reason": "first_navigation_iteration_uses_initial_scan_map",
        }
    if history_views < reconstruction_window_views:
        return {
            **base,
            "request_update": False,
            "commit_point_map": False,
            "reason": "insufficient_buffered_views",
        }
    if mode == "every_observation":
        return {
            **base,
            "request_update": True,
            "commit_point_map": True,
            "reason": "every_observation",
        }
    translated = bool(
        preceding_action == "MOVE_FORWARD"
        and preceding_displacement_m >= minimum_translation_m
    )
    if mode == "defer_commit_until_translation":
        # Keep Stream3R temporally synchronized with every RGB-D observation,
        # but expose a new cumulative point map to PTv3 only after measured
        # translation.  State-only turns are target independent and cannot
        # change the last quality-accepted map used by navigation.
        return {
            **base,
            "request_update": True,
            "commit_point_map": translated,
            "reason": (
                "translation_available"
                if translated
                else "stream_state_advance_without_map_commit"
            ),
        }
    return {
        **base,
        "request_update": translated,
        "commit_point_map": translated,
        "reason": (
            "translation_available"
            if translated
            else "deferred_until_translation"
        ),
    }


def quaternion_rotation_xyzw(rotation: Any) -> np.ndarray:
    """Return a 3x3 rotation matrix from a Habitat quaternion object."""

    x, y, z, w = (
        float(rotation.x),
        float(rotation.y),
        float(rotation.z),
        float(rotation.w),
    )
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def sensor_pose_c2w_opengl(agent_state: Any, sensor_uuid: str = "rgb") -> np.ndarray:
    """Read the current Habitat sensor pose without consulting a goal."""

    sensor_state = agent_state.sensor_states.get(sensor_uuid, agent_state)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = quaternion_rotation_xyzw(sensor_state.rotation)
    pose[:3, 3] = np.asarray(sensor_state.position, dtype=np.float32)
    return pose


def opengl_c2w_to_opencv_w2c(pose_c2w_opengl: np.ndarray) -> np.ndarray:
    """Convert Habitat/OpenGL camera pose to an OpenCV world-to-camera matrix."""

    c2w = np.asarray(pose_c2w_opengl, dtype=np.float32)
    if c2w.shape != (4, 4):
        raise ValueError(f"Expected a 4x4 camera pose, got {c2w.shape}")
    gl_to_cv = np.diag([1.0, -1.0, -1.0, 1.0]).astype(np.float32)
    return gl_to_cv @ np.linalg.inv(c2w).astype(np.float32)


@dataclass(frozen=True)
class RGBDMapConfig:
    hfov_deg: float = 90.0
    pixel_stride: int = 8
    voxel_size_m: float = 0.05
    minimum_depth_m: float = 0.05
    maximum_depth_m: float = 5.0
    maximum_voxels: int = 131_072

    def validate(self) -> None:
        if not 1.0 <= self.hfov_deg < 179.0:
            raise ValueError("hfov_deg must be in [1, 179)")
        if self.pixel_stride < 1:
            raise ValueError("pixel_stride must be positive")
        if self.voxel_size_m <= 0:
            raise ValueError("voxel_size_m must be positive")
        if not 0 <= self.minimum_depth_m < self.maximum_depth_m:
            raise ValueError("depth limits are invalid")
        if self.maximum_voxels < 128:
            raise ValueError("maximum_voxels must be at least 128")


class CumulativeRGBDMap:
    """Deterministic online colored point cloud registered with agent odometry.

    One representative is kept per world-space voxel.  The update accepts only
    RGB, depth and the current camera pose; ObjectNav goal coordinates are not
    part of this interface.
    """

    def __init__(self, config: RGBDMapConfig | None = None) -> None:
        self.config = config or RGBDMapConfig()
        self.config.validate()
        self._voxels: dict[tuple[int, int, int], tuple[np.ndarray, np.ndarray]] = {}
        self.frames_seen = 0
        self.valid_depth_samples_seen = 0

    def __len__(self) -> int:
        return len(self._voxels)

    def update(
        self,
        rgb: np.ndarray,
        depth_m: np.ndarray,
        pose_c2w_opengl: np.ndarray,
    ) -> dict[str, Any]:
        image = np.asarray(rgb, dtype=np.uint8)[..., :3]
        depth = np.asarray(depth_m, dtype=np.float32).squeeze()
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"Expected HWC RGB, got {image.shape}")
        if depth.shape != image.shape[:2]:
            raise ValueError(
                f"RGB/depth dimensions differ: {image.shape[:2]} vs {depth.shape}"
            )
        pose = np.asarray(pose_c2w_opengl, dtype=np.float32)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("camera pose must be a finite 4x4 matrix")

        height, width = depth.shape
        stride = self.config.pixel_stride
        rows = np.arange(stride // 2, height, stride, dtype=np.int64)
        columns = np.arange(stride // 2, width, stride, dtype=np.int64)
        vv, uu = np.meshgrid(rows, columns, indexing="ij")
        sampled_depth = depth[vv, uu]
        valid = (
            np.isfinite(sampled_depth)
            & (sampled_depth >= self.config.minimum_depth_m)
            & (sampled_depth <= self.config.maximum_depth_m)
        )
        sampled_count = int(valid.sum())
        self.frames_seen += 1
        self.valid_depth_samples_seen += sampled_count
        if sampled_count == 0:
            return {
                "frame_index": self.frames_seen - 1,
                "valid_depth_samples": 0,
                "new_voxels": 0,
                "updated_voxels": 0,
                "cumulative_voxels": len(self),
            }

        z = sampled_depth[valid]
        u = uu[valid].astype(np.float32)
        v = vv[valid].astype(np.float32)
        focal = float(width) / (
            2.0 * math.tan(math.radians(self.config.hfov_deg) / 2.0)
        )
        cx = (float(width) - 1.0) / 2.0
        cy = (float(height) - 1.0) / 2.0
        # Habitat camera coordinates follow OpenGL: +x right, +y up, -z view.
        points_camera = np.stack(
            [
                (u - cx) * z / focal,
                -(v - cy) * z / focal,
                -z,
            ],
            axis=1,
        ).astype(np.float32)
        points_world = (
            points_camera @ pose[:3, :3].T + pose[:3, 3]
        ).astype(np.float32)
        colors = image[vv[valid], uu[valid]].astype(np.uint8)
        grid = np.floor(points_world / self.config.voxel_size_m).astype(np.int64)

        # Stable unique keeps one deterministic representative from this frame.
        _, unique_indices = np.unique(grid, axis=0, return_index=True)
        unique_indices.sort()
        new_voxels = 0
        updated_voxels = 0
        for index in unique_indices.tolist():
            key = tuple(int(value) for value in grid[index])
            exists = key in self._voxels
            if not exists and len(self._voxels) >= self.config.maximum_voxels:
                continue
            self._voxels[key] = (points_world[index].copy(), colors[index].copy())
            if exists:
                updated_voxels += 1
            else:
                new_voxels += 1
        return {
            "frame_index": self.frames_seen - 1,
            "valid_depth_samples": sampled_count,
            "new_voxels": new_voxels,
            "updated_voxels": updated_voxels,
            "cumulative_voxels": len(self),
        }

    def arrays(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._voxels:
            return (
                np.zeros((0, 3), dtype=np.float32),
                np.zeros((0, 3), dtype=np.uint8),
                np.zeros((0,), dtype=np.float32),
            )
        ordered_keys = sorted(self._voxels)
        points = np.stack([self._voxels[key][0] for key in ordered_keys]).astype(
            np.float32
        )
        colors = np.stack([self._voxels[key][1] for key in ordered_keys]).astype(
            np.uint8
        )
        # Simulator depth is treated as measured RGB-D, hence unit confidence.
        confidence = np.ones(len(points), dtype=np.float32)
        return points, colors, confidence


def depth_sector_clearance(depth_m: np.ndarray) -> dict[str, float]:
    """Robust near-field clearances used only for collision prevention."""

    depth = np.asarray(depth_m, dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise ValueError(f"Expected HW depth, got {depth.shape}")
    height, width = depth.shape
    y0, y1 = int(height * 0.35), max(int(height * 0.80), 1)
    sectors = {
        "left": depth[y0:y1, : max(width // 3, 1)],
        "center": depth[y0:y1, width // 3 : max(2 * width // 3, width // 3 + 1)],
        "right": depth[y0:y1, 2 * width // 3 :],
    }
    result: dict[str, float] = {}
    for name, values in sectors.items():
        valid = values[np.isfinite(values) & (values > 0)]
        result[name] = float(np.percentile(valid, 20.0)) if len(valid) else 0.0
    return result


def cosine_scene_change(
    previous_feature: np.ndarray | None,
    current_feature: np.ndarray | None,
) -> float | None:
    if previous_feature is None or current_feature is None:
        return None
    left = np.asarray(previous_feature, dtype=np.float64).reshape(-1)
    right = np.asarray(current_feature, dtype=np.float64).reshape(-1)
    if left.shape != right.shape or not len(left):
        return None
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denominator <= 1e-12:
        return None
    return float(np.clip(1.0 - np.dot(left, right) / denominator, 0.0, 2.0))


def review_objectnav_action(
    *,
    raw_action: str,
    depth_m: np.ndarray,
    step_index: int,
    previous_collision: bool,
    pose_visit_count: int,
    ptv3_summary: Mapping[str, Any] | None,
    scene_change: float | None,
    minimum_stop_steps: int = 12,
    forward_clearance_m: float = 0.45,
) -> dict[str, Any]:
    """Apply target-coordinate-free RGB-D/PTv3 safety and loop correction."""

    action = str(raw_action).upper()
    if action not in OBJECTNAV_ACTIONS:
        action = "STOP"
    clearance = depth_sector_clearance(depth_m)
    approved = action
    reasons: list[str] = []
    ptv3_valid = bool(ptv3_summary and ptv3_summary.get("valid"))

    if action == "MOVE_FORWARD" and (
        previous_collision or clearance["center"] < float(forward_clearance_m)
    ):
        approved = (
            "TURN_LEFT" if clearance["left"] >= clearance["right"] else "TURN_RIGHT"
        )
        reasons.append(
            "previous_collision" if previous_collision else "rgbd_forward_clearance"
        )
    elif action == "STOP" and int(step_index) < int(minimum_stop_steps) and ptv3_valid:
        # CorrectNav occasionally emits an immediate stop before observing a
        # scene.  Require a small causal 3D context, then turn toward the more
        # open side.  PTv3 validity is mandatory for this intervention.
        approved = (
            "TURN_LEFT" if clearance["left"] >= clearance["right"] else "TURN_RIGHT"
        )
        reasons.append("ptv3_rejects_premature_stop")
    elif pose_visit_count >= 4 and ptv3_valid:
        if clearance["center"] >= float(forward_clearance_m):
            approved = "MOVE_FORWARD"
        else:
            approved = (
                "TURN_LEFT"
                if clearance["left"] >= clearance["right"]
                else "TURN_RIGHT"
            )
        if approved != action:
            reasons.append("ptv3_loop_recovery")

    return {
        "raw_action": action,
        "approved_action": approved,
        "overridden": approved != action,
        "reasons": reasons,
        "clearance_m": clearance,
        "ptv3_valid": ptv3_valid,
        "scene_change": scene_change,
        "goal_coordinates_used": False,
    }


def objectnav_metrics(
    *,
    initial_distance_m: float,
    final_distance_m: float,
    path_length_m: float,
    stop_called: bool,
    success_distance_m: float,
) -> dict[str, float]:
    """Match Habitat ObjectNav Success, SPL and SoftSPL definitions."""

    initial = float(initial_distance_m)
    final = float(final_distance_m)
    path = float(path_length_m)
    if not all(math.isfinite(value) for value in (initial, final, path)):
        raise ValueError("ObjectNav metric inputs must be finite")
    if initial < 0 or final < 0 or path < 0:
        raise ValueError("ObjectNav metric inputs must be non-negative")
    success = float(bool(stop_called) and final < float(success_distance_m))
    efficiency = initial / max(initial, path, 1.0e-8)
    soft_success = max(0.0, 1.0 - final / max(initial, 1.0e-8))
    return {
        "success": success,
        "spl": success * efficiency,
        "soft_spl": soft_success * efficiency,
    }
