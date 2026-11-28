from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Sequence

import cv2
import numpy as np


CORRECTNAV_ACTION_SPACE = ("MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT", "STOP")
CORRECTNAV_CODE_COMMIT = "f719e7fd77dd115572b9829ff4d43956b9c75467"

_ACTION_PATTERN = re.compile(
    r"\b(move\s+forward|forward|turn\s+left|turn\s+right|stop)\b",
    flags=re.IGNORECASE,
)
_ACTION_MAP = {
    "move forward": "MOVE_FORWARD",
    "forward": "MOVE_FORWARD",
    "turn left": "TURN_LEFT",
    "turn right": "TURN_RIGHT",
    "stop": "STOP",
}
_OFFICIAL_R2R_ACTION_PATTERN = re.compile(
    r"\b(forward|turn\s+left|turn\s+right|stop)\b",
    flags=re.IGNORECASE,
)


def parse_correctnav_actions(text: str, limit: int = 4) -> list[str]:
    """Parse CorrectNav's free-form answer into the four Habitat actions."""
    normalized = " ".join(str(text).replace("_", " ").split())
    actions = [
        _ACTION_MAP[" ".join(match.group(1).lower().split())]
        for match in _ACTION_PATTERN.finditer(normalized)
    ]
    return actions[: max(int(limit), 0)]


def parse_correctnav_official_four_actions(text: str) -> list[str]:
    """Parse the first action from each of the public evaluator's four CSV fields.

    The public loop indexes exactly ``output.split(',')[0:4]``.  It leaves
    ``act`` stale/unbound when a field has no match; this implementation fails
    explicitly so malformed generations cannot silently alter the baseline.
    """

    fields = str(text).split(",")
    if len(fields) < 4:
        raise ValueError(
            f"CorrectNav official4 produced {len(fields)}/4 comma-separated fields"
        )
    actions: list[str] = []
    for index, field in enumerate(fields[:4]):
        match = _OFFICIAL_R2R_ACTION_PATTERN.search(field)
        if match is None:
            raise ValueError(
                f"CorrectNav official4 field {index} contains no valid action"
            )
        actions.append(_ACTION_MAP[" ".join(match.group(1).lower().split())])
    return actions


def _images_to_hwc_uint8(images: np.ndarray, image_size: int) -> np.ndarray:
    array = np.asarray(images)
    if array.ndim != 4:
        raise ValueError(f"Expected four-dimensional images, got {array.shape}")
    if array.shape[1] == 3:
        array = np.transpose(array, (0, 2, 3, 1))
    if array.shape[-1] != 3:
        raise ValueError(f"Expected RGB images, got {array.shape}")
    if np.issubdtype(array.dtype, np.floating):
        array = np.rint(np.clip(array, 0.0, 1.0) * 255.0)
    array = np.clip(array, 0, 255).astype(np.uint8)
    return np.stack(
        [
            cv2.resize(frame, (image_size, image_size), interpolation=cv2.INTER_AREA)
            for frame in array
        ],
        axis=0,
    )


def _uniform_indices(num_views: int, max_views: int) -> np.ndarray:
    if num_views < 1:
        raise ValueError("At least one RGB observation is required.")
    if max_views <= 0 or num_views <= max_views:
        return np.arange(num_views, dtype=np.int64)
    return np.rint(np.linspace(0, num_views - 1, max_views)).astype(np.int64)


def _to_camera_points(
    world_points: np.ndarray,
    extrinsic_w2c: np.ndarray,
) -> np.ndarray:
    points = np.asarray(world_points, dtype=np.float32)
    extrinsic = np.asarray(extrinsic_w2c, dtype=np.float32)
    if points.ndim != 3 or points.shape[-1] != 3:
        raise ValueError(f"Expected point map [H,W,3], got {points.shape}")
    if extrinsic.shape == (4, 4):
        extrinsic = extrinsic[:3, :4]
    if extrinsic.shape != (3, 4):
        raise ValueError(f"Expected world-to-camera matrix [3,4], got {extrinsic.shape}")
    rotation = extrinsic[:, :3]
    translation = extrinsic[:, 3]
    return points @ rotation.T + translation


def assess_current_forward_clearance(
    current_points_camera: np.ndarray,
    current_confidence: np.ndarray,
    *,
    confidence_percentile: float = 50.0,
    min_confidence: float = 1e-5,
    roi_width_fraction: float = 0.4,
    roi_top_fraction: float = 0.25,
    roi_bottom_fraction: float = 0.75,
    min_trusted_pixels: int = 64,
    min_trusted_fraction: float = 0.02,
    near_quantile: float = 0.10,
) -> Dict[str, Any]:
    """Estimate frontal clearance from the latest zplusm point map.

    OpenCV camera coordinates are used: +z points forward.  The lower image
    strip is excluded so that floor pixels do not masquerade as an obstacle.
    """
    points = np.asarray(current_points_camera, dtype=np.float32)
    confidence = np.asarray(current_confidence, dtype=np.float32)
    if points.shape[:2] != confidence.shape or points.shape[-1] != 3:
        raise ValueError(
            f"Point/confidence shapes do not agree: {points.shape}, {confidence.shape}"
        )

    height, width = confidence.shape
    x0 = int(round(width * (0.5 - roi_width_fraction / 2.0)))
    x1 = int(round(width * (0.5 + roi_width_fraction / 2.0)))
    y0 = int(round(height * roi_top_fraction))
    y1 = int(round(height * roi_bottom_fraction))
    x0, x1 = max(x0, 0), min(max(x1, x0 + 1), width)
    y0, y1 = max(y0, 0), min(max(y1, y0 + 1), height)

    finite = np.isfinite(points).all(axis=-1) & np.isfinite(confidence)
    positive_depth = points[..., 2] > 1e-5
    globally_valid = finite & positive_depth & (confidence > min_confidence)
    if globally_valid.any():
        threshold = max(
            float(min_confidence),
            float(np.percentile(confidence[globally_valid], confidence_percentile)),
        )
    else:
        threshold = float(min_confidence)

    roi = np.zeros_like(confidence, dtype=bool)
    roi[y0:y1, x0:x1] = True
    trusted = roi & globally_valid & (confidence >= threshold)
    trusted_depth = points[..., 2][trusted]
    roi_pixels = int(roi.sum())
    trusted_pixels = int(trusted.sum())
    trusted_fraction = trusted_pixels / max(roi_pixels, 1)
    geometry_reliable = (
        trusted_pixels >= int(min_trusted_pixels)
        and trusted_fraction >= float(min_trusted_fraction)
    )
    near_depth = (
        float(np.quantile(trusted_depth, float(near_quantile)))
        if trusted_pixels
        else None
    )
    median_depth = float(np.median(trusted_depth)) if trusted_pixels else None

    return {
        "camera_convention": "OpenCV world_to_camera; +z is forward",
        "roi_xyxy_pixels": [x0, y0, x1, y1],
        "confidence_percentile": float(confidence_percentile),
        "confidence_threshold": float(threshold),
        "trusted_pixels": trusted_pixels,
        "roi_pixels": roi_pixels,
        "trusted_fraction": float(trusted_fraction),
        "geometry_reliable": bool(geometry_reliable),
        "near_depth_m": near_depth,
        "median_depth_m": median_depth,
        "near_quantile": float(near_quantile),
    }


def review_first_action(
    actions: Sequence[str],
    current_points_camera: np.ndarray,
    current_confidence: np.ndarray,
    *,
    forward_step_m: float = 0.25,
    safety_margin_m: float = 0.20,
) -> Dict[str, Any]:
    """Fail closed on an unsafe first forward action.

    CorrectNav predicts an action chunk, but only its first action is approved.
    A fresh observation and reconstruction are required after execution.
    """
    normalized = [str(action).upper() for action in actions]
    invalid = [action for action in normalized if action not in CORRECTNAV_ACTION_SPACE]
    if invalid:
        raise ValueError(f"Unknown CorrectNav actions: {invalid}")
    raw_first = normalized[0] if normalized else "STOP"
    clearance = assess_current_forward_clearance(
        current_points_camera=current_points_camera,
        current_confidence=current_confidence,
    )
    required_clearance = float(forward_step_m + safety_margin_m)

    if raw_first == "MOVE_FORWARD":
        if not clearance["geometry_reliable"]:
            approved = "STOP"
            decision = "blocked_forward_unreliable_geometry"
        elif float(clearance["near_depth_m"]) < required_clearance:
            approved = "STOP"
            decision = "blocked_forward_insufficient_clearance"
        else:
            approved = raw_first
            decision = "approved_forward"
    else:
        approved = raw_first
        decision = "approved_non_forward_action"

    return {
        "raw_first_action": raw_first,
        "approved_action": approved,
        "overridden": approved != raw_first,
        "decision": decision,
        "forward_step_m": float(forward_step_m),
        "safety_margin_m": float(safety_margin_m),
        "required_clearance_m": required_clearance,
        "geometry": clearance,
        "execution_policy": "execute_one_action_then_reobserve_and_reconstruct",
        "deferred_unexecuted_actions": normalized[1:],
    }


def prepare_correctnav_scene_package(
    export_dict: Dict[str, np.ndarray],
    output_dir: str,
    instruction: str,
    *,
    max_views: int = 12,
    image_size: int = 384,
    zplusm_weights_sha256: str = "",
) -> Dict[str, str]:
    """Package zplusm reconstruction and RGB history for CorrectNav inference."""
    required = {"world_points", "world_points_conf", "images", "extrinsic", "intrinsic"}
    missing = sorted(required.difference(export_dict))
    if missing:
        raise KeyError(f"Missing zplusm export fields: {missing}")

    images = _images_to_hwc_uint8(export_dict["images"], image_size=image_size)
    indices = _uniform_indices(len(images), max_views=max_views)
    current_view = int(indices[-1])
    current_points_camera = _to_camera_points(
        np.asarray(export_dict["world_points"])[current_view],
        np.asarray(export_dict["extrinsic"])[current_view],
    )
    current_confidence = np.asarray(
        export_dict["world_points_conf"], dtype=np.float32
    )[current_view]
    geometry = assess_current_forward_clearance(
        current_points_camera=current_points_camera,
        current_confidence=current_confidence,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    package_path = output / "correctnav_scene_input.npz"
    manifest_path = output / "correctnav_scene_manifest.json"
    np.savez_compressed(
        package_path,
        images_uint8=images[indices],
        source_view_indices=indices,
        current_points_camera=current_points_camera.astype(np.float32),
        current_confidence=current_confidence.astype(np.float32),
        current_extrinsic_w2c=np.asarray(export_dict["extrinsic"])[current_view].astype(
            np.float32
        ),
        current_intrinsic=np.asarray(export_dict["intrinsic"])[current_view].astype(
            np.float32
        ),
    )
    manifest = {
        "schema": "nav3r-correctnav-scene/v1",
        "producer": "Nav3R zplusm Phase3am",
        "zplusm_weights_sha256": zplusm_weights_sha256,
        "correctnav_code_commit": CORRECTNAV_CODE_COMMIT,
        "instruction": str(instruction).strip(),
        "action_space": list(CORRECTNAV_ACTION_SPACE),
        "rgb_history": {
            "shape": list(images[indices].shape),
            "dtype": "uint8",
            "source_view_indices": indices.tolist(),
        },
        "current_view_index": current_view,
        "geometry_precheck": geometry,
        "contract": {
            "semantic_policy_input": "RGB observation history plus language instruction",
            "reconstruction_role": "first-action geometry confidence and clearance gate",
            "execution_policy": "one approved action per closed-loop iteration",
            "point_cloud_fed_directly_to_correctnav": False,
        },
        "files": {"tensor_package": package_path.name},
    }
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return {
        "package": str(package_path.resolve()),
        "manifest": str(manifest_path.resolve()),
    }


def build_reviewed_correctnav_plan(
    *,
    model_text: str,
    instruction: str,
    current_points_camera: np.ndarray,
    current_confidence: np.ndarray,
    action_limit: int = 4,
    model_path: str = "",
) -> Dict[str, Any]:
    actions = parse_correctnav_actions(model_text, limit=action_limit)
    review = review_first_action(
        actions=actions,
        current_points_camera=current_points_camera,
        current_confidence=current_confidence,
    )
    return {
        "schema": "nav3r-correctnav-plan/v1",
        "instruction": str(instruction).strip(),
        "is_correctnav_policy_output": True,
        "correctnav_model_path": str(model_path),
        "model_text": str(model_text),
        "parsed_actions": actions,
        "action_space": list(CORRECTNAV_ACTION_SPACE),
        "first_action_review": review,
        "approved_action": review["approved_action"],
        "limitations": (
            "This bridge validates only the first action against the latest "
            "reconstruction. Closed-loop execution must acquire a new RGB "
            "observation and rerun reconstruction before the next action."
        ),
    }
