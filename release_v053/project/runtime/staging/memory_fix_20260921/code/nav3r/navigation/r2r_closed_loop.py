from __future__ import annotations

import math
import time
from dataclasses import dataclass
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
POLICY_MODES = ("official4", "single1", "single1_zplusm")


class SemanticPolicy(Protocol):
    def predict(
        self,
        images_rgb: np.ndarray,
        instruction: str,
        prediction_horizon: int,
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

    @property
    def execution_chunk(self) -> int:
        return 4 if self.policy_mode == "official4" else 1

    @property
    def use_zplusm_gate(self) -> bool:
        return self.policy_mode == "single1_zplusm"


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


def _rgb_observation(observation: Mapping[str, Any]) -> np.ndarray:
    rgb = np.asarray(observation["rgb"])
    if rgb.ndim != 3 or rgb.shape[-1] not in (3, 4):
        raise ValueError(f"Expected HWC RGB observation, got {rgb.shape}")
    return np.ascontiguousarray(rgb[..., :3].astype(np.uint8, copy=False))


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


def run_r2r_episode(
    *,
    env: Any,
    initial_observation: Mapping[str, Any],
    semantic_policy: SemanticPolicy,
    settings: EpisodeSettings,
    geometry_provider: GeometryProvider | None = None,
    episode_id: str = "",
) -> Dict[str, Any]:
    """Run one CorrectNav episode with reproducible action scheduling.

    `official4` executes up to four actions from each six-action prediction,
    matching the upstream CorrectNav evaluator. `single1` executes only the
    first action and re-observes. `single1_zplusm` uses the same one-step
    schedule and changes only unsafe forward actions, isolating the geometry
    gate from the receding-horizon control change.
    """

    if settings.use_zplusm_gate and geometry_provider is None:
        raise ValueError("single1_zplusm requires a geometry provider")

    observation: Mapping[str, Any] = initial_observation
    instruction = _instruction_text(observation)
    rgb_history = [_rgb_observation(observation)]
    step_records: list[Dict[str, Any]] = []
    inference_calls = 0
    reconstruction_calls = 0
    oracle_success = False
    started = time.perf_counter()

    initial_metrics = env.get_metrics()
    oracle_success = (
        _distance_to_goal(initial_metrics) < settings.success_distance_m
    )

    while not bool(env.episode_over) and len(step_records) < settings.max_steps:
        policy_frames = uniformly_sample_frames(
            rgb_history,
            settings.max_history_frames,
        )
        policy_result = dict(
            semantic_policy.predict(
                images_rgb=policy_frames,
                instruction=instruction,
                prediction_horizon=settings.prediction_horizon,
            )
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
                )
                approved_action = str(geometry_review["approved_action"])
                geometry_runtime = dict(geometry_result.get("runtime", {}))

            habitat_action = ACTION_TO_HABITAT[approved_action]
            observation = env.step(int(habitat_action))
            metrics = dict(env.get_metrics())
            distance = _distance_to_goal(metrics)
            oracle_success = oracle_success or (
                distance < settings.success_distance_m
            )
            step_records.append(
                {
                    "step": len(step_records) + 1,
                    "raw_action": raw_action,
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
                    "collision_count": _collision_count(metrics),
                    "geometry_review": geometry_review,
                    "geometry_runtime": geometry_runtime,
                }
            )
            if not bool(env.episode_over):
                rgb_history.append(_rgb_observation(observation))

    final_metrics = dict(env.get_metrics())
    duration = time.perf_counter() - started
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
        "success": _finite_float(final_metrics.get("success", 0.0)),
        "spl": _finite_float(final_metrics.get("spl", 0.0)),
        "distance_to_goal": _distance_to_goal(final_metrics),
        "collision_count": _collision_count(final_metrics),
        "duration_seconds": float(duration),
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
            "ne": None,
            "os": None,
            "mean_collisions": None,
            "total_overrides": 0,
        }

    return {
        "episodes_complete": len(complete),
        "episodes_error": len(errors),
        "sr": float(np.mean([float(r["success"]) for r in complete])),
        "spl": float(np.mean([float(r["spl"]) for r in complete])),
        "ne": float(
            np.mean([float(r["distance_to_goal"]) for r in complete])
        ),
        "os": float(
            np.mean([float(r["oracle_success"]) for r in complete])
        ),
        "mean_collisions": float(
            np.mean([float(r.get("collision_count", 0)) for r in complete])
        ),
        "total_overrides": int(
            sum(int(r.get("overrides", 0)) for r in complete)
        ),
        "total_steps": int(sum(int(r.get("steps", 0)) for r in complete)),
        "total_inference_calls": int(
            sum(int(r.get("inference_calls", 0)) for r in complete)
        ),
        "total_reconstruction_calls": int(
            sum(int(r.get("reconstruction_calls", 0)) for r in complete)
        ),
    }
