from __future__ import annotations

import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Protocol, Sequence

import numpy as np

from nav3r.integration.correctnav_bridge import (
    CORRECTNAV_ACTION_SPACE,
    review_first_action,
)


ACTION_TO_HABITAT = {
    "STOP": 0,
    "MOVE_FORWARD": 1,
    "TURN_LEFT": 2,
    "TURN_RIGHT": 3,
}
POLICY_MODES = (
    "official4",
    "single1",
    "single1_zplusm",
    "fis_single1",
    "fis_single1_zplusm",
)
VLNCE_NDTW_BACKEND = "fastdtw_0.3.4_radius1_compat"
VLNCE_FASTDTW_VERSION = "0.3.4"
VLNCE_FASTDTW_RADIUS = 1
VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256 = (
    "2350fa6ec36bcad186eaf81f46eff35181baf04e324f522de8aeb43d0243f64f"
)


class SemanticPolicy(Protocol):
    def predict(
        self,
        images_rgb: np.ndarray,
        instruction: str,
        prediction_horizon: int,
        **kwargs: Any,
    ) -> Mapping[str, Any]: ...


class GeometryProvider(Protocol):
    def reconstruct(self, images_rgb: np.ndarray) -> Mapping[str, Any]: ...


@dataclass(frozen=True)
class EpisodeSettings:
    policy_mode: str
    prediction_horizon: int = 6
    max_history_frames: int = 12
    max_reconstruction_frames: int = 8
    max_steps: int = 162
    success_distance_m: float = 3.0
    safety_margin_m: float = 0.20

    def __post_init__(self) -> None:
        if self.policy_mode not in POLICY_MODES:
            raise ValueError(f"Unknown policy mode: {self.policy_mode}")
        if self.prediction_horizon < 1:
            raise ValueError("prediction_horizon must be positive")
        if self.max_history_frames < 1:
            raise ValueError("max_history_frames must be positive")
        if self.max_reconstruction_frames < 1:
            raise ValueError("max_reconstruction_frames must be positive")
        if self.max_steps < 1:
            raise ValueError("max_steps must be positive")
        if self.safety_margin_m < 0:
            raise ValueError("safety_margin_m must be nonnegative")

    @property
    def execution_chunk(self) -> int:
        return 4 if self.policy_mode == "official4" else 1

    @property
    def use_zplusm_gate(self) -> bool:
        return self.policy_mode in {"single1_zplusm", "fis_single1_zplusm"}

    @property
    def use_fis(self) -> bool:
        return self.policy_mode in {"fis_single1", "fis_single1_zplusm"}


def uniformly_sample_frames(
    frames: Sequence[np.ndarray],
    max_frames: int,
) -> np.ndarray:
    if not frames:
        raise ValueError("At least one RGB frame is required")
    limit = max(int(max_frames), 1)
    if len(frames) <= limit:
        indices = np.arange(len(frames), dtype=np.int64)
    else:
        indices = np.rint(
            np.linspace(0, len(frames) - 1, limit)
        ).astype(np.int64)
    return np.stack([np.asarray(frames[int(i)]) for i in indices], axis=0)


def uniformly_sample_indices(length: int, max_frames: int) -> np.ndarray:
    if length < 1:
        raise ValueError("At least one observation is required")
    limit = max(int(max_frames), 1)
    if length <= limit:
        return np.arange(length, dtype=np.int64)
    return np.rint(np.linspace(0, length - 1, limit)).astype(np.int64)


def official_correctnav_sample_indices(
    length: int, max_frames: int
) -> np.ndarray:
    """Match ``np.linspace(..., dtype=int)`` in public CorrectNav R2R eval."""

    if length < 1:
        raise ValueError("At least one observation is required")
    limit = max(int(max_frames), 1)
    if length <= limit:
        return np.arange(length, dtype=np.int64)
    return np.linspace(0, length - 1, limit, dtype=np.int64)


def _rgb_observation(observation: Mapping[str, Any]) -> np.ndarray:
    rgb = np.asarray(observation["rgb"])
    if rgb.ndim != 3 or rgb.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HWC RGB observation, got {rgb.shape}")
    return np.ascontiguousarray(rgb[..., :3].astype(np.uint8, copy=False))


def prepare_official_correctnav_rgb(frames_rgb: np.ndarray) -> np.ndarray:
    """Mirror ``eval_vln_r2r_6.py`` BGR2RGB + 384x384 OpenCV preprocessing."""

    import cv2

    frames = np.asarray(frames_rgb, dtype=np.uint8)
    if frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError(f"Expected THWC RGB history, got {frames.shape}")
    converted = [
        cv2.resize(
            cv2.cvtColor(frame, cv2.COLOR_BGR2RGB),
            (384, 384),
        )
        for frame in frames
    ]
    return np.ascontiguousarray(np.stack(converted, axis=0))


def _depth_observation(observation: Mapping[str, Any]) -> np.ndarray:
    depth = np.asarray(observation["depth"], dtype=np.float32).squeeze()
    if depth.ndim != 2:
        raise ValueError(f"Expected HW depth observation, got {depth.shape}")
    return np.ascontiguousarray(depth)


def _quaternion_rotation_xyzw(rotation: Any) -> np.ndarray:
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


def _sensor_pose_c2w(env: Any) -> np.ndarray:
    if not hasattr(env, "sim"):
        return np.eye(4, dtype=np.float32)
    state = env.sim.get_agent_state()
    sensor_state = state.sensor_states.get("rgb", state)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = _quaternion_rotation_xyzw(sensor_state.rotation)
    pose[:3, 3] = np.asarray(sensor_state.position, dtype=np.float32)
    return pose


def _agent_position(env: Any) -> np.ndarray:
    if hasattr(env, "sim"):
        state = env.sim.get_agent_state()
        position = np.asarray(state.position, dtype=np.float64)
    else:
        position = np.asarray(_sensor_pose_c2w(env)[:3, 3], dtype=np.float64)
    if position.shape != (3,) or not np.isfinite(position).all():
        raise RuntimeError(f"invalid Habitat agent position for DTW: {position}")
    return position


def exact_dtw_euclidean(
    trajectory: Sequence[Sequence[float]],
    reference_path: Sequence[Sequence[float]],
) -> float:
    observed = np.asarray(trajectory, dtype=np.float64)
    reference = np.asarray(reference_path, dtype=np.float64)
    for name, values in (("trajectory", observed), ("reference_path", reference)):
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 3:
            raise ValueError(f"{name} must be a nonempty Nx3 array, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite coordinates")
    previous = np.full(reference.shape[0] + 1, np.inf, dtype=np.float64)
    previous[0] = 0.0
    for position in observed:
        current = np.full(reference.shape[0] + 1, np.inf, dtype=np.float64)
        for index, target in enumerate(reference, start=1):
            distance = float(np.linalg.norm(position - target, ord=2))
            current[index] = distance + min(
                previous[index], current[index - 1], previous[index - 1]
            )
        previous = current
    result = float(previous[-1])
    if not math.isfinite(result):
        raise RuntimeError("exact DTW produced a non-finite distance")
    return result


def _dtw_with_window(
    observed: np.ndarray,
    reference: np.ndarray,
    window: Sequence[tuple[int, int]] | None,
) -> tuple[float, list[tuple[int, int]]]:
    if window is None:
        pairs = [
            (i, j)
            for i in range(len(observed))
            for j in range(len(reference))
        ]
    else:
        pairs = list(window)
    cells: dict[tuple[int, int], tuple[float, int, int]] = {
        (0, 0): (0.0, 0, 0)
    }
    infinity = (float("inf"), 0, 0)
    for i_zero, j_zero in pairs:
        i, j = i_zero + 1, j_zero + 1
        distance = float(
            np.linalg.norm(observed[i_zero] - reference[j_zero], ord=2)
        )
        candidates = (
            (cells.get((i - 1, j), infinity)[0] + distance, i - 1, j),
            (cells.get((i, j - 1), infinity)[0] + distance, i, j - 1),
            (cells.get((i - 1, j - 1), infinity)[0] + distance, i - 1, j - 1),
        )
        cells[(i, j)] = min(candidates, key=lambda value: value[0])
    end = (len(observed), len(reference))
    if end not in cells or not math.isfinite(cells[end][0]):
        raise RuntimeError("FastDTW compatibility window does not reach the endpoint")
    path: list[tuple[int, int]] = []
    i, j = end
    while i != 0 or j != 0:
        path.append((i - 1, j - 1))
        _, i, j = cells[(i, j)]
    path.reverse()
    return float(cells[end][0]), path


def _expand_fastdtw_window(
    path: Sequence[tuple[int, int]], len_x: int, len_y: int, radius: int
) -> list[tuple[int, int]]:
    coarse = set(path)
    for i, j in path:
        for a in range(-radius, radius + 1):
            for b in range(-radius, radius + 1):
                coarse.add((i + a, j + b))
    expanded: set[tuple[int, int]] = set()
    for i, j in coarse:
        expanded.update(
            ((2 * i, 2 * j), (2 * i, 2 * j + 1),
             (2 * i + 1, 2 * j), (2 * i + 1, 2 * j + 1))
        )
    window: list[tuple[int, int]] = []
    start_j = 0
    for i in range(len_x):
        new_start_j: int | None = None
        for j in range(start_j, len_y):
            if (i, j) in expanded:
                window.append((i, j))
                if new_start_j is None:
                    new_start_j = j
            elif new_start_j is not None:
                break
        if new_start_j is None:
            raise RuntimeError("FastDTW compatibility expansion produced an empty row")
        start_j = new_start_j
    return window


def fastdtw_0_3_4_radius1_euclidean(
    trajectory: Sequence[Sequence[float]],
    reference_path: Sequence[Sequence[float]],
) -> float:
    observed = np.asarray(trajectory, dtype=np.float64)
    reference = np.asarray(reference_path, dtype=np.float64)
    for name, values in (("trajectory", observed), ("reference_path", reference)):
        if values.ndim != 2 or values.shape[0] < 1 or values.shape[1] != 3:
            raise ValueError(f"{name} must be a nonempty Nx3 array, got {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"{name} contains non-finite coordinates")

    def recurse(x: np.ndarray, y: np.ndarray) -> tuple[float, list[tuple[int, int]]]:
        if len(x) < 3 or len(y) < 3:
            return _dtw_with_window(x, y, None)
        x_reduced = np.asarray(
            [(x[i] + x[i + 1]) / 2 for i in range(0, len(x) - len(x) % 2, 2)]
        )
        y_reduced = np.asarray(
            [(y[i] + y[i + 1]) / 2 for i in range(0, len(y) - len(y) % 2, 2)]
        )
        _, coarse_path = recurse(x_reduced, y_reduced)
        window = _expand_fastdtw_window(coarse_path, len(x), len(y), radius=1)
        return _dtw_with_window(x, y, window)

    distance, _ = recurse(observed, reference)
    if not math.isfinite(distance):
        raise RuntimeError("FastDTW compatibility implementation returned non-finite distance")
    return float(distance)


def vlnce_ndtw_sdtw(
    trajectory: Sequence[Sequence[float]],
    reference_path: Sequence[Sequence[float]],
    *,
    success_distance_m: float,
    success: float,
) -> Dict[str, float | int | str]:
    reference = np.asarray(reference_path, dtype=np.float64)
    if success_distance_m <= 0 or not math.isfinite(float(success_distance_m)):
        raise ValueError("nDTW success distance must be finite and positive")
    distance = fastdtw_0_3_4_radius1_euclidean(trajectory, reference)
    ndtw = math.exp(
        -distance / (int(reference.shape[0]) * float(success_distance_m))
    )
    sdtw = float(success) * ndtw
    if not all(math.isfinite(value) for value in (ndtw, sdtw)):
        raise RuntimeError("nDTW/SDTW produced a non-finite value")
    return {
        "ndtw": float(ndtw),
        "sdtw": float(sdtw),
        "dtw_distance": float(distance),
        "success_distance_m": float(success_distance_m),
        "trajectory_positions": [
            [float(value) for value in position] for position in trajectory
        ],
        "trajectory_position_count": int(len(trajectory)),
        "reference_position_count": int(reference.shape[0]),
        "backend": VLNCE_NDTW_BACKEND,
        "fastdtw_version": VLNCE_FASTDTW_VERSION,
        "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
        "fastdtw_source_archive_sha256": VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
        "reference_source": "r2r_v1_3_episode_reference_path",
    }


def _annotate_video_frame(
    frame_rgb: np.ndarray,
    *,
    instruction: str,
    action: str,
    distance_to_goal: float,
    slow_subgoal: Mapping[str, Any] | str | None,
    slow_refresh: bool,
    gate_override: bool,
) -> np.ndarray:
    import cv2

    frame = np.asarray(frame_rgb, dtype=np.uint8).copy()
    height, width = frame.shape[:2]
    overlay_height = min(max(118, height // 3), height)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (width, overlay_height), (0, 0, 0), -1)
    frame = cv2.addWeighted(overlay, 0.62, frame, 0.38, 0.0)
    instruction_text = " ".join(str(instruction).split())
    if isinstance(slow_subgoal, Mapping):
        subgoal_text = str(slow_subgoal.get("text", "N/A"))
    else:
        subgoal_text = str(slow_subgoal or "N/A")
    subgoal_text = " ".join(subgoal_text.split())
    max_chars = max(24, width // 9)
    lines = [
        f"Instruction: {instruction_text[:max_chars]}",
        f"Action: {action}  DTG: {distance_to_goal:.2f}m",
        f"Slow subgoal: {subgoal_text[:max_chars]}",
        f"Slow refresh: {int(slow_refresh)}  Gate override: {int(gate_override)}",
    ]
    for index, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (8, 24 + 26 * index),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
    return frame


def _instruction_text(observation: Mapping[str, Any]) -> str:
    instruction = observation.get("instruction")
    if isinstance(instruction, Mapping):
        return str(instruction.get("text", "")).strip()
    return str(instruction or "").strip()


def _distance_to_goal(metrics: Mapping[str, Any]) -> float:
    try:
        return float(metrics.get("distance_to_goal", float("inf")))
    except (TypeError, ValueError):
        return float("inf")


def _collision_count(metrics: Mapping[str, Any]) -> int:
    collisions = metrics.get("collisions", {})
    if isinstance(collisions, Mapping):
        try:
            return int(collisions.get("count", 0))
        except (TypeError, ValueError):
            return 0
    return 0


def _finite_float(value: Any, default: float = 0.0) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return float(default)
    return result if math.isfinite(result) else float(default)


def inference_repeatability_audit(
    first: Mapping[str, Any],
    second: Mapping[str, Any],
    *,
    max_abs_logit_drift: float,
) -> Dict[str, Any]:
    """Compare two policy calls made before any environment transition."""

    tolerance = float(max_abs_logit_drift)
    if tolerance < 0 or not math.isfinite(tolerance):
        raise ValueError("repeatability tolerance must be finite and nonnegative")
    first_actions = [str(value).upper() for value in first.get("actions", [])]
    second_actions = [str(value).upper() for value in second.get("actions", [])]
    actions_exact = first_actions == second_actions
    text_exact = str(first.get("text", "")) == str(second.get("text", ""))
    first_logits = first.get("action_logits")
    second_logits = second.get("action_logits")
    logits_compared = first_logits is not None or second_logits is not None
    logits_shape: list[int] | None = None
    max_abs_drift = 0.0
    logits_finite = True
    logits_shape_equal = True
    if logits_compared:
        if first_logits is None or second_logits is None:
            logits_shape_equal = False
            max_abs_drift = float("inf")
        else:
            left = np.asarray(first_logits, dtype=np.float64)
            right = np.asarray(second_logits, dtype=np.float64)
            logits_shape = list(left.shape)
            logits_shape_equal = left.shape == right.shape
            logits_finite = bool(np.isfinite(left).all() and np.isfinite(right).all())
            max_abs_drift = (
                float(np.max(np.abs(left - right)))
                if logits_shape_equal and left.size and logits_finite
                else (0.0 if logits_shape_equal and not left.size else float("inf"))
            )
    first_subgoal = first.get("slow_subgoal")
    second_subgoal = second.get("slow_subgoal")
    slow_subgoal_categories_exact = True
    if isinstance(first_subgoal, Mapping) or isinstance(second_subgoal, Mapping):
        if not isinstance(first_subgoal, Mapping) or not isinstance(second_subgoal, Mapping):
            slow_subgoal_categories_exact = False
        else:
            slow_subgoal_categories_exact = all(
                first_subgoal.get(key) == second_subgoal.get(key)
                for key in ("visible", "direction_bin", "distance_bin")
            )
    passed = (
        actions_exact
        and text_exact
        and logits_shape_equal
        and logits_finite
        and max_abs_drift <= tolerance
        and slow_subgoal_categories_exact
    )
    audit = {
        "schema": "nav3r-correctnav-inference-repeatability/v1",
        "status": "passed" if passed else "failed",
        "same_input_repeated_without_environment_step": True,
        "max_abs_logit_drift_tolerance": tolerance,
        "max_abs_logit_drift": max_abs_drift,
        "actions_exact": actions_exact,
        "text_exact": text_exact,
        "logits_compared": logits_compared,
        "logits_shape": logits_shape,
        "logits_shape_equal": logits_shape_equal,
        "logits_finite": logits_finite,
        "slow_subgoal_categories_exact": slow_subgoal_categories_exact,
    }
    if not passed:
        raise RuntimeError(f"same-input inference repeatability failed: {audit}")
    return audit


def run_r2r_episode(
    *,
    env: Any,
    initial_observation: Mapping[str, Any],
    semantic_policy: SemanticPolicy,
    settings: EpisodeSettings,
    geometry_provider: GeometryProvider | None = None,
    episode_id: str = "",
    sample_identity: str = "",
    goal_positions: Sequence[Sequence[float]] | None = None,
    reference_path: Sequence[Sequence[float]] | None = None,
    video_path: Path | None = None,
    video_fps: int = 4,
    repeatability_probe: bool = False,
    repeatability_max_abs_logit_drift: float = 1.0e-5,
) -> Dict[str, Any]:
    """Run one CorrectNav episode with reproducible action scheduling.

    `official4` executes up to four actions from each six-action prediction,
    matching the upstream CorrectNav evaluator. `single1` executes only the
    first action and re-observes. `single1_zplusm` uses the same one-step
    schedule and changes only unsafe forward actions, isolating the geometry
    gate from the receding-horizon control change.
    """

    if settings.use_zplusm_gate and geometry_provider is None:
        raise ValueError("the selected geometry-gated mode requires a geometry provider")
    if reference_path is None:
        raise ValueError("R2R episode requires a finite nonempty Nx3 reference_path")
    reference_positions = np.asarray(reference_path, dtype=np.float64)
    if (
        reference_positions.ndim != 2
        or reference_positions.shape[0] < 1
        or reference_positions.shape[1] != 3
        or not np.isfinite(reference_positions).all()
    ):
        raise ValueError("R2R episode requires a finite nonempty Nx3 reference_path")

    reset_episode = getattr(semantic_policy, "reset_episode", None)
    if callable(reset_episode):
        reset_episode()

    observation: Mapping[str, Any] = initial_observation
    instruction = _instruction_text(observation)
    rgb_history = [_rgb_observation(observation)]
    pose_history = [_sensor_pose_c2w(env)]
    navigation_positions = [_agent_position(env)]
    video_frames: list[np.ndarray] = []
    step_records: list[Dict[str, Any]] = []
    inference_calls = 0
    repeatability_probe_seconds = 0.0
    reconstruction_calls = 0
    oracle_success = False
    started = time.perf_counter()

    initial_metrics = env.get_metrics()
    oracle_success = (
        _distance_to_goal(initial_metrics) < settings.success_distance_m
    )
    if video_path is not None:
        video_frames.append(
            _annotate_video_frame(
                rgb_history[0],
                instruction=instruction,
                action="START",
                distance_to_goal=_distance_to_goal(initial_metrics),
                slow_subgoal=None,
                slow_refresh=False,
                gate_override=False,
            )
        )
    previous_collision_count = _collision_count(initial_metrics)
    previous_collision = False
    previous_gate_conflict = False

    while not bool(env.episode_over) and len(step_records) < settings.max_steps:
        decision_started = time.perf_counter()
        if settings.policy_mode == "official4":
            history_indices = official_correctnav_sample_indices(
                len(rgb_history), settings.max_history_frames
            )
        else:
            history_start = max(0, len(rgb_history) - settings.max_history_frames)
            history_indices = np.arange(
                history_start, len(rgb_history), dtype=np.int64
            )
        policy_frames = np.stack(
            [rgb_history[int(index)] for index in history_indices], axis=0
        )
        policy_history_length = len(rgb_history)
        policy_history_sampling_profile = (
            "correctnav_eval_vln_r2r_6_np_linspace_dtype_int"
            if settings.policy_mode == "official4"
            else "rolling_recent"
        )
        policy_poses = np.stack(
            [pose_history[int(index)] for index in history_indices], axis=0
        )
        policy_kwargs: Dict[str, Any] = {}
        if settings.use_fis:
            policy_kwargs = {
                "depth_m": _depth_observation(observation),
                "current_pose_c2w": pose_history[-1],
                "history_poses_c2w": policy_poses,
                "step_index": len(step_records),
                "previous_collision": previous_collision,
                "gate_conflict": previous_gate_conflict,
            }
        predict_kwargs = {
            "images_rgb": policy_frames,
            "instruction": instruction,
            "prediction_horizon": settings.prediction_horizon,
            **policy_kwargs,
        }
        if settings.policy_mode == "official4":
            predict_kwargs.update(
                {
                    "images_rgb": prepare_official_correctnav_rgb(policy_frames),
                    "frame_timestamps_seconds": [
                        float(index) for index in history_indices
                    ],
                    "video_duration_seconds": float(len(rgb_history)),
                }
            )
        existing_repeatability = getattr(
            semantic_policy, "inference_repeatability_audit", None
        )
        if repeatability_probe and existing_repeatability is None and inference_calls == 0:
            repeatability_probe_started = time.perf_counter()
            first_result = dict(semantic_policy.predict(**predict_kwargs))
            if callable(reset_episode):
                reset_episode()
            repeatability_probe_seconds = float(
                time.perf_counter() - repeatability_probe_started
            )
            decision_started += repeatability_probe_seconds
            policy_result = dict(semantic_policy.predict(**predict_kwargs))
            repeatability = inference_repeatability_audit(
                first_result,
                policy_result,
                max_abs_logit_drift=repeatability_max_abs_logit_drift,
            )
            repeatability["probe_extra_seconds"] = repeatability_probe_seconds
            repeatability["excluded_from_navigation_efficiency_metrics"] = True
            setattr(
                semantic_policy, "inference_repeatability_audit", repeatability
            )
            inference_calls += 1
        else:
            policy_result = dict(
                semantic_policy.predict(**predict_kwargs)
            )
            inference_calls += 1
        raw_actions = [
            str(action).upper() for action in policy_result.get("actions", [])
        ]
        invalid = [
            action
            for action in raw_actions
            if action not in CORRECTNAV_ACTION_SPACE
        ]
        if invalid:
            raise ValueError(f"Semantic policy returned invalid actions: {invalid}")
        if not raw_actions:
            raw_actions = ["STOP"]

        for chunk_index, raw_action in enumerate(
            raw_actions[: settings.execution_chunk]
        ):
            if bool(env.episode_over) or len(step_records) >= settings.max_steps:
                break

            force_max_step_stop = (
                len(step_records) + 1 >= settings.max_steps
            )
            approved_action = "STOP" if force_max_step_stop else raw_action
            geometry_review: Dict[str, Any] | None = None
            geometry_runtime: Dict[str, Any] | None = None
            if (
                not force_max_step_stop
                and settings.use_zplusm_gate
                and raw_action == "MOVE_FORWARD"
            ):
                reconstruction_frames = uniformly_sample_frames(
                    rgb_history,
                    settings.max_reconstruction_frames,
                )
                geometry_result = dict(
                    geometry_provider.reconstruct(reconstruction_frames)
                )
                reconstruction_calls += 1
                geometry_review = review_first_action(
                    actions=[raw_action],
                    current_points_camera=np.asarray(
                        geometry_result["current_points_camera"]
                    ),
                    current_confidence=np.asarray(
                        geometry_result["current_confidence"]
                    ),
                    safety_margin_m=settings.safety_margin_m,
                )
                approved_action = str(geometry_review["approved_action"])
                geometry_runtime = dict(geometry_result.get("runtime", {}))

            habitat_action = ACTION_TO_HABITAT[approved_action]
            input_pose_c2w = pose_history[-1].copy()
            input_has_rgb = "rgb" in observation
            input_depth_value = observation.get("depth")
            input_depth_array = (
                np.asarray(input_depth_value, dtype=np.float32)
                if input_depth_value is not None
                else np.asarray([], dtype=np.float32)
            )
            input_depth_valid = bool(
                input_depth_array.size
                and np.isfinite(input_depth_array).any()
                and np.any(input_depth_array > 0)
            )
            observation = env.step(int(habitat_action))
            metrics = dict(env.get_metrics())
            distance = _distance_to_goal(metrics)
            collision_count = _collision_count(metrics)
            previous_collision = collision_count > previous_collision_count
            previous_collision_count = collision_count
            previous_gate_conflict = approved_action != raw_action
            oracle_success = oracle_success or (
                distance < settings.success_distance_m
            )
            result_pose_c2w = _sensor_pose_c2w(env)
            result_agent_position = _agent_position(env)
            if not np.array_equal(result_agent_position, navigation_positions[-1]):
                navigation_positions.append(result_agent_position)
            point_valid = bool(policy_result.get("point_available", False))
            modality_validity = {
                "language": bool(instruction),
                "rgb": input_has_rgb,
                "depth": input_depth_valid,
                "point": point_valid,
            }
            step_records.append(
                {
                    "step": len(step_records) + 1,
                    "input_sample_identity": str(sample_identity),
                    "policy_observation_history_length": int(
                        policy_history_length
                    ),
                    "policy_history_indices": [
                        int(index) for index in history_indices
                    ],
                    "policy_input_frame_count": int(len(policy_frames)),
                    "policy_history_sampling_profile": (
                        policy_history_sampling_profile
                    ),
                    "input_pose_c2w": input_pose_c2w.tolist(),
                    "result_pose_c2w": result_pose_c2w.tolist(),
                    "goal_positions": [
                        [float(value) for value in position]
                        for position in (goal_positions or [])
                    ],
                    "goal_positions_are_logging_only": True,
                    "modality_validity": modality_validity,
                    "modality_used": dict(
                        policy_result.get(
                            "modality_used",
                            {
                                "language": True,
                                "rgb": True,
                                "depth": bool(settings.use_fis and input_depth_valid),
                                "point": bool(settings.use_fis and point_valid),
                            },
                        )
                    ),
                    "fis_ablation": policy_result.get("fis_ablation", "full"),
                    "raw_action": raw_action,
                    "predicted_action_chunk": list(raw_actions),
                    "chunk_index": int(chunk_index),
                    "approved_action": approved_action,
                    "habitat_action": int(habitat_action),
                    "overridden": approved_action != raw_action,
                    "forced_max_step_stop": force_max_step_stop,
                    "model_text": (
                        str(policy_result.get("text", ""))
                        if chunk_index == 0
                        else ""
                    ),
                    "distance_to_goal": distance,
                    "collision_count": collision_count,
                    "collision_event": bool(previous_collision),
                    "action_logits": (
                        policy_result.get("action_logits")
                        if chunk_index == 0
                        else None
                    ),
                    "action_confidence": policy_result.get("confidence"),
                    "stop_probability": policy_result.get("stop_probability"),
                    "slow_refresh": bool(
                        policy_result.get("slow_refresh", False)
                    ),
                    "slow_refresh_reasons": list(
                        policy_result.get("slow_refresh_reasons", [])
                    ),
                    "slow_subgoal": policy_result.get("slow_subgoal"),
                    "point_available": policy_result.get("point_available"),
                    "point_age": policy_result.get("point_age"),
                    "point_runtime": policy_result.get("point_runtime"),
                    "policy_runtime": policy_result.get("runtime"),
                    "geometry_review": geometry_review,
                    "geometry_runtime": geometry_runtime,
                    "end_to_end_seconds": float(
                        time.perf_counter() - decision_started
                    ),
                }
            )
            next_rgb = None
            if not bool(env.episode_over) or video_path is not None:
                next_rgb = _rgb_observation(observation)
            if not bool(env.episode_over):
                assert next_rgb is not None
                rgb_history.append(next_rgb)
                pose_history.append(result_pose_c2w)
            if video_path is not None:
                assert next_rgb is not None
                video_frames.append(
                    _annotate_video_frame(
                        next_rgb,
                        instruction=instruction,
                        action=approved_action,
                        distance_to_goal=distance,
                        slow_subgoal=policy_result.get("slow_subgoal"),
                        slow_refresh=bool(
                            policy_result.get("slow_refresh", False)
                        ),
                        gate_override=approved_action != raw_action,
                    )
                )

    video_bytes = 0
    if video_path is not None:
        if not video_frames:
            raise RuntimeError("refusing to write an empty R2R video")
        import imageio.v2 as imageio

        video_path.parent.mkdir(parents=True, exist_ok=True)
        imageio.mimsave(video_path, video_frames, fps=int(video_fps), macro_block_size=1)
        video_bytes = video_path.stat().st_size
        if video_bytes <= 0:
            raise RuntimeError(f"video writer produced an empty file: {video_path}")

    final_metrics = dict(env.get_metrics())
    if "success" not in final_metrics or "spl" not in final_metrics:
        raise RuntimeError("Habitat metrics omit required success/SPL values")
    success = _finite_float(final_metrics["success"])
    spl = _finite_float(final_metrics["spl"])
    dtw_metrics = vlnce_ndtw_sdtw(
        navigation_positions,
        reference_positions,
        success_distance_m=settings.success_distance_m,
        success=success,
    )
    duration = time.perf_counter() - started - repeatability_probe_seconds
    return {
        "schema": "nav3r-r2r-episode/v1",
        "status": "complete",
        "episode_id": str(episode_id),
        "instruction": instruction,
        "policy_mode": settings.policy_mode,
        "execution_chunk": settings.execution_chunk,
        "prediction_horizon": settings.prediction_horizon,
        "max_steps": settings.max_steps,
        "steps": len(step_records),
        "inference_calls": inference_calls,
        "reconstruction_calls": reconstruction_calls,
        "overrides": sum(
            int(record["overridden"]) for record in step_records
        ),
        "oracle_success": int(oracle_success),
        "success": success,
        "spl": spl,
        "ndtw": dtw_metrics["ndtw"],
        "sdtw": dtw_metrics["sdtw"],
        "dtw_audit": dtw_metrics,
        "distance_to_goal": _distance_to_goal(final_metrics),
        "collision_count": _collision_count(final_metrics),
        "duration_seconds": float(duration),
        "repeatability_probe_seconds_excluded": repeatability_probe_seconds,
        "video_path": str(video_path) if video_path is not None else None,
        "video_bytes": int(video_bytes),
        "inference_repeatability_audit": getattr(
            semantic_policy, "inference_repeatability_audit", None
        ),
        "trace": step_records,
    }


def summarize_episode_records(
    records: Sequence[Mapping[str, Any]],
) -> Dict[str, Any]:
    complete = [record for record in records if record.get("status") == "complete"]
    errors = [record for record in records if record.get("status") == "error"]
    if not complete:
        return {
            "episodes_complete": 0,
            "episodes_error": len(errors),
            "sr": None,
            "spl": None,
            "ndtw": None,
            "sdtw": None,
            "ne": None,
            "os": None,
            "mean_collisions": None,
            "collision_episode_rate": None,
            "collision_per_step_rate": None,
            "total_overrides": 0,
            "action_override_rate": None,
            "slow_refresh_ratio": None,
            "mean_policy_inference_seconds": None,
            "mean_point_refresh_seconds": None,
            "invalid_action_rate": None,
            "episode_throughput_per_second": None,
            "max_main_cuda_memory_allocated_mib": None,
            "max_point_cuda_memory_allocated_mib": None,
        }

    required_metric_fields = (
        "success", "spl", "ndtw", "sdtw", "distance_to_goal", "oracle_success"
    )
    for index, record in enumerate(complete):
        for field in required_metric_fields:
            if field not in record or not math.isfinite(float(record[field])):
                raise RuntimeError(
                    f"complete episode {index} omits finite required metric {field}"
                )

    traces = [step for record in complete for step in record.get("trace", [])]
    policy_latencies = [
        float(step["policy_runtime"]["inference_seconds"])
        for step in traces
        if isinstance(step.get("policy_runtime"), Mapping)
        and step["policy_runtime"].get("inference_seconds") is not None
    ]
    point_latencies = [
        float(step["point_runtime"]["seconds"])
        for step in traces
        if isinstance(step.get("point_runtime"), Mapping)
        and step["point_runtime"].get("status") == "complete"
        and step["point_runtime"].get("seconds") is not None
    ]
    end_to_end_latencies = [
        float(step["end_to_end_seconds"])
        for step in traces
        if step.get("end_to_end_seconds") is not None
    ]
    main_memory = [
        float(step["policy_runtime"]["peak_cuda_memory_allocated_mib"])
        for step in traces
        if isinstance(step.get("policy_runtime"), Mapping)
        and step["policy_runtime"].get("peak_cuda_memory_allocated_mib") is not None
    ]
    point_memory = [
        float(step["point_runtime"]["peak_cuda_memory_allocated_mib"])
        for step in traces
        if isinstance(step.get("point_runtime"), Mapping)
        and step["point_runtime"].get("peak_cuda_memory_allocated_mib") is not None
    ]
    total_steps = sum(int(r.get("steps", 0)) for r in complete)
    total_overrides = sum(int(r.get("overrides", 0)) for r in complete)
    return {
        "episodes_complete": len(complete),
        "episodes_error": len(errors),
        "sr": float(np.mean([float(r["success"]) for r in complete])),
        "spl": float(np.mean([float(r["spl"]) for r in complete])),
        "ndtw": float(np.mean([float(r["ndtw"]) for r in complete])),
        "sdtw": float(np.mean([float(r["sdtw"]) for r in complete])),
        "ne": float(
            np.mean([float(r["distance_to_goal"]) for r in complete])
        ),
        "os": float(
            np.mean([float(r["oracle_success"]) for r in complete])
        ),
        "mean_collisions": float(
            np.mean([float(r.get("collision_count", 0)) for r in complete])
        ),
        "collision_episode_rate": float(
            np.mean(
                [float(int(r.get("collision_count", 0)) > 0) for r in complete]
            )
        ),
        "collision_per_step_rate": float(
            sum(float(r.get("collision_count", 0)) for r in complete)
            / max(sum(int(r.get("steps", 0)) for r in complete), 1)
        ),
        "total_overrides": int(
            total_overrides
        ),
        "action_override_rate": float(total_overrides / max(total_steps, 1)),
        "slow_refresh_ratio": float(
            sum(int(bool(step.get("slow_refresh", False))) for step in traces)
            / max(len(traces), 1)
        ),
        "mean_policy_inference_seconds": (
            float(np.mean(policy_latencies)) if policy_latencies else None
        ),
        "mean_end_to_end_step_seconds": (
            float(np.mean(end_to_end_latencies)) if end_to_end_latencies else None
        ),
        "mean_point_refresh_seconds": (
            float(np.mean(point_latencies)) if point_latencies else None
        ),
        "invalid_action_rate": 0.0,
        "episode_throughput_per_second": float(
            len(complete)
            / max(
                sum(float(record.get("duration_seconds", 0.0)) for record in complete),
                1e-9,
            )
        ),
        "max_main_cuda_memory_allocated_mib": (
            max(main_memory) if main_memory else None
        ),
        "max_point_cuda_memory_allocated_mib": (
            max(point_memory) if point_memory else None
        ),
        "total_steps": int(total_steps),
        "total_inference_calls": int(
            sum(int(r.get("inference_calls", 0)) for r in complete)
        ),
        "total_reconstruction_calls": int(
            sum(int(r.get("reconstruction_calls", 0)) for r in complete)
        ),
    }
