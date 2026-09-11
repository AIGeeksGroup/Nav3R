from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Sequence, Tuple

import cv2
import numpy as np


NAVR1_ACTION_SPACE = ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")
NAVR1_CODE_COMMIT = "701f7cfbd05df224ee20fcdbc25c14345b00c851"


def _images_to_hwc_uint8(images: np.ndarray, image_size: int) -> np.ndarray:
    array = np.asarray(images)
    if array.ndim != 4:
        raise ValueError(f"Expected images with four dimensions, got {array.shape}")
    if array.shape[1] == 3:
        array = np.transpose(array, (0, 2, 3, 1))
    if array.shape[-1] != 3:
        raise ValueError(f"Expected RGB images, got {array.shape}")

    if np.issubdtype(array.dtype, np.floating):
        array = np.clip(array, 0.0, 1.0)
        array = np.rint(array * 255.0).astype(np.uint8)
    else:
        array = np.clip(array, 0, 255).astype(np.uint8)

    resized = [
        cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
        for frame in array
    ]
    return np.stack(resized, axis=0)


def _uniform_view_indices(num_views: int, max_views: int) -> np.ndarray:
    if num_views < 1:
        raise ValueError("At least one view is required.")
    if max_views <= 0 or num_views <= max_views:
        return np.arange(num_views, dtype=np.int64)
    return np.rint(np.linspace(0, num_views - 1, max_views)).astype(np.int64)


def _camera_to_world(extrinsic_w2c: np.ndarray) -> np.ndarray:
    extrinsic = np.asarray(extrinsic_w2c, dtype=np.float32)
    if extrinsic.ndim != 3 or extrinsic.shape[-2:] not in {(3, 4), (4, 4)}:
        raise ValueError(f"Expected camera extrinsics as [S,3,4] or [S,4,4], got {extrinsic.shape}")
    if extrinsic.shape[-2:] == (3, 4):
        homogeneous = np.tile(np.eye(4, dtype=np.float32), (extrinsic.shape[0], 1, 1))
        homogeneous[:, :3, :4] = extrinsic
        extrinsic = homogeneous
    return np.linalg.inv(extrinsic).astype(np.float32)


def _select_and_normalize_points(
    points: np.ndarray,
    colors: np.ndarray,
    confidence: np.ndarray,
    max_points: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    point_array = np.asarray(points, dtype=np.float32)
    flat_points = point_array.reshape(-1, 3)
    flat_colors = np.asarray(colors).reshape(-1, 3)
    flat_confidence = np.asarray(confidence, dtype=np.float32).reshape(-1)
    count = min(len(flat_points), len(flat_colors), len(flat_confidence))
    flat_points = flat_points[:count]
    flat_colors = flat_colors[:count]
    flat_confidence = flat_confidence[:count]

    valid = (
        np.isfinite(flat_points).all(axis=1)
        & np.isfinite(flat_confidence)
        & (flat_confidence > 1e-5)
    )
    flat_source_indices = np.arange(count, dtype=np.int64)[valid]
    flat_points = flat_points[valid]
    flat_colors = flat_colors[valid]
    flat_confidence = flat_confidence[valid]
    if len(flat_points) == 0:
        raise ValueError("No finite, confident zplusm points are available for Nav-R1.")

    keep_count = min(max(int(max_points), 1), len(flat_points))
    if len(flat_points) > keep_count:
        # Pure confidence top-k repeatedly selected the same small surface patch:
        # multi-view point maps contain many near-duplicate high-confidence pixels.
        # Preserve image/view coverage first, then use a small confidence reserve.
        quality_floor = float(np.percentile(flat_confidence, 25.0))
        eligible = np.flatnonzero(flat_confidence >= quality_floor)
        coverage_count = min(len(eligible), max(1, int(round(keep_count * 0.875))))

        if point_array.ndim >= 4:
            points_per_view = int(np.prod(point_array.shape[1:-1]))
            valid_view_ids = flat_source_indices // max(points_per_view, 1)
            eligible_view_ids = valid_view_ids[eligible]
            view_ids = np.unique(eligible_view_ids)
            quotas = np.full(len(view_ids), coverage_count // len(view_ids), dtype=np.int64)
            quotas[: coverage_count % len(view_ids)] += 1
            coverage_parts = []
            for view_id, quota in zip(view_ids, quotas):
                candidates = eligible[eligible_view_ids == view_id]
                if quota <= 0:
                    continue
                if len(candidates) <= quota:
                    coverage_parts.append(candidates)
                else:
                    positions = np.rint(
                        np.linspace(0, len(candidates) - 1, int(quota))
                    ).astype(np.int64)
                    coverage_parts.append(candidates[positions])
            coverage_indices = (
                np.unique(np.concatenate(coverage_parts))
                if coverage_parts
                else np.empty(0, dtype=np.int64)
            )
        else:
            positions = np.rint(
                np.linspace(0, len(eligible) - 1, coverage_count)
            ).astype(np.int64)
            coverage_indices = np.unique(eligible[positions])

        remaining = keep_count - len(coverage_indices)
        selected_mask = np.zeros(len(flat_points), dtype=bool)
        selected_mask[coverage_indices] = True
        confidence_order = np.argsort(-flat_confidence, kind="stable")
        confidence_indices = confidence_order[~selected_mask[confidence_order]][:remaining]
        indices = np.concatenate((coverage_indices, confidence_indices))
        # Restore source order so later deterministic voxelization sees coherent
        # per-view raster order instead of confidence-clustered point runs.
        indices = indices[np.argsort(flat_source_indices[indices], kind="stable")]
        flat_points = flat_points[indices]
        flat_colors = flat_colors[indices]
        flat_confidence = flat_confidence[indices]

    if np.issubdtype(flat_colors.dtype, np.floating):
        flat_colors = np.rint(np.clip(flat_colors, 0.0, 1.0) * 255.0)
    flat_colors = np.clip(flat_colors, 0, 255).astype(np.uint8)

    center = np.median(flat_points, axis=0).astype(np.float32)
    radii = np.linalg.norm(flat_points - center, axis=1)
    scale = float(np.percentile(radii, 95.0))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    normalized = ((flat_points - center) / scale).astype(np.float32)
    return (
        flat_points.astype(np.float32),
        normalized,
        flat_colors,
        flat_confidence.astype(np.float32),
        center,
        scale,
    )


def _wrap_degrees(angle: float) -> float:
    return (float(angle) + 180.0) % 360.0 - 180.0


def build_offline_camera_plan(
    poses_c2w: np.ndarray,
    start_view: int = 0,
    goal_view: int = -1,
    turn_degrees: float = 30.0,
    forward_step: float = 0.25,
) -> Dict[str, Any]:
    """Create a transparent offline action preview along observed camera poses.

    This is a geometry executor, not a replacement for a trained Nav-R1 policy.
    It lets us validate the action contract before a live robot/Habitat loop exists.
    """
    poses = np.asarray(poses_c2w, dtype=np.float32)
    num_views = int(poses.shape[0])
    if num_views < 2:
        raise ValueError("At least two camera poses are required to build a navigation plan.")
    start = min(max(int(start_view), 0), num_views - 1)
    goal = num_views - 1 if int(goal_view) < 0 else min(max(int(goal_view), 0), num_views - 1)
    step_direction = 1 if goal >= start else -1
    view_path = list(range(start, goal + step_direction, step_direction))

    actions = []
    for source, target in zip(view_path[:-1], view_path[1:]):
        source_pose = poses[source]
        target_pose = poses[target]
        delta = target_pose[:3, 3] - source_pose[:3, 3]
        planar_distance = float(np.linalg.norm(delta[[0, 2]]))
        camera_forward = source_pose[:3, 2]
        current_yaw = math.degrees(math.atan2(float(camera_forward[0]), float(camera_forward[2])))
        desired_yaw = math.degrees(math.atan2(float(delta[0]), float(delta[2])))
        yaw_delta = _wrap_degrees(desired_yaw - current_yaw)

        turn_count = int(round(abs(yaw_delta) / max(float(turn_degrees), 1e-6)))
        turn_action = "TURN_LEFT" if yaw_delta < 0 else "TURN_RIGHT"
        for _ in range(turn_count):
            actions.append(
                {
                    "action": turn_action,
                    "source_view": source,
                    "target_view": target,
                    "reason": f"align_heading({yaw_delta:.1f}deg)",
                }
            )

        forward_count = max(1, int(round(planar_distance / max(float(forward_step), 1e-6))))
        for _ in range(forward_count):
            actions.append(
                {
                    "action": "MOVE_FORWARD",
                    "source_view": source,
                    "target_view": target,
                    "reason": f"follow_observed_baseline({planar_distance:.3f})",
                }
            )

    actions.append(
        {
            "action": "STOP",
            "source_view": goal,
            "target_view": goal,
            "reason": "offline_goal_view_reached",
        }
    )
    return {
        "planner": "observed_camera_path_geometry_executor",
        "is_navr1_policy_output": False,
        "start_view": start,
        "goal_view": goal,
        "view_path": view_path,
        "action_space": list(NAVR1_ACTION_SPACE),
        "actions": actions,
        "limitations": (
            "This plan follows camera poses already observed by zplusm. It validates "
            "the Nav-R1 action interface but does not claim semantic goal grounding "
            "or closed-loop collision avoidance."
        ),
    }


def prepare_navr1_scene_package(
    export_dict: Dict[str, np.ndarray],
    output_dir: str,
    instruction: str = "",
    max_points: int = 8192,
    max_views: int = 8,
    image_size: int = 224,
    start_view: int = 0,
    goal_view: int = -1,
    zplusm_weights_sha256: str = "",
) -> Dict[str, str]:
    """Write a real zplusm-to-Nav-R1 scene package without random placeholders."""
    required = {"world_points", "world_points_conf", "images", "extrinsic", "intrinsic"}
    missing = sorted(required.difference(export_dict))
    if missing:
        raise KeyError(f"Missing zplusm export fields: {missing}")

    images_uint8 = _images_to_hwc_uint8(export_dict["images"], image_size=image_size)
    view_indices = _uniform_view_indices(len(images_uint8), max_views=max_views)
    selected_images = images_uint8[view_indices]

    source_images = np.asarray(export_dict["images"])
    if source_images.shape[1] == 3:
        source_colors = np.transpose(source_images, (0, 2, 3, 1))
    else:
        source_colors = source_images
    (
        points_world,
        points_normalized,
        point_colors,
        point_confidence,
        point_center,
        point_scale,
    ) = _select_and_normalize_points(
        points=export_dict["world_points"],
        colors=source_colors,
        confidence=export_dict["world_points_conf"],
        max_points=max_points,
    )

    poses_c2w = _camera_to_world(export_dict["extrinsic"])
    selected_poses = poses_c2w[view_indices]
    selected_intrinsics = np.asarray(export_dict["intrinsic"], dtype=np.float32)[view_indices]
    plan = build_offline_camera_plan(
        poses_c2w=selected_poses,
        start_view=start_view,
        goal_view=goal_view,
    )
    plan["instruction"] = instruction.strip()

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    package_path = output / "navr1_scene_input.npz"
    manifest_path = output / "navr1_scene_manifest.json"
    plan_path = output / "navr1_navigation_plan.json"

    np.savez_compressed(
        package_path,
        images_uint8=selected_images,
        image_mask=np.ones(len(selected_images), dtype=np.float32),
        point_cloud_world=points_world,
        point_cloud_normalized=points_normalized,
        point_colors_uint8=point_colors,
        point_confidence=point_confidence,
        point_center=point_center,
        point_scale=np.asarray([point_scale], dtype=np.float32),
        poses_c2w=selected_poses,
        intrinsics=selected_intrinsics,
        source_view_indices=view_indices,
    )

    manifest = {
        "schema": "nav3r-navr1-scene/v1",
        "producer": "Nav3R zplusm Phase3am",
        "zplusm_weights_sha256": zplusm_weights_sha256,
        "navr1_code_commit": NAVR1_CODE_COMMIT,
        "instruction": instruction.strip(),
        "action_space": list(NAVR1_ACTION_SPACE),
        "inputs": {
            "images": {
                "shape": list(selected_images.shape),
                "dtype": "uint8",
                "range": [0, 255],
            },
            "point_cloud_normalized": {
                "shape": list(points_normalized.shape),
                "dtype": "float32",
                "normalization": "(world_xyz - point_center) / point_scale",
            },
            "poses_c2w": {
                "shape": list(selected_poses.shape),
                "camera_convention": "camera_to_world",
            },
        },
        "camera_policy": "estimated_from_zplusm_first_pass",
        "official_navr1_checkpoint_required_for_semantic_policy": True,
        "random_placeholder_data_used": False,
        "files": {
            "tensor_package": package_path.name,
            "offline_navigation_plan": plan_path.name,
        },
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    plan_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "package": str(package_path.resolve()),
        "manifest": str(manifest_path.resolve()),
        "plan": str(plan_path.resolve()),
    }
