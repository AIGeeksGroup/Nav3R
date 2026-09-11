#!/usr/bin/env python3
"""Collect train-only first-deviation planner corrections for the FIS flywheel."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nav3r.navigation.correctnav_fis_policy import CorrectNavFISPolicy, _pose_vector
from scripts.build_correctnav_fis_training_samples import goal_auxiliary_targets
from nav3r.navigation.r2r_closed_loop import (
    ACTION_TO_HABITAT,
    _depth_observation,
    _instruction_text,
    _rgb_observation,
    _sensor_pose_c2w,
)


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def quaternion_list(rotation: Any) -> list[float]:
    return [float(rotation.x), float(rotation.y), float(rotation.z), float(rotation.w)]


ACTION_NAMES = {
    0: "STOP",
    1: "MOVE_FORWARD",
    2: "TURN_LEFT",
    3: "TURN_RIGHT",
}


def write_rgb(path: Path, image_rgb: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    written = cv2.imwrite(str(path), cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR))
    if not written or not path.is_file() or path.stat().st_size <= 0:
        raise RuntimeError(f"failed to write flywheel keyframe: {path}")


def build_env(args: argparse.Namespace) -> Any:
    root = str(args.correctnav_root.resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    import habitat
    from habitat.config.read_write import read_write
    from config_utils import r2r_w_config

    config = r2r_w_config(
        path=str(args.habitat_config.resolve()),
        stage="train",
        img_size=args.sensor_size,
    )
    with read_write(config):
        if hasattr(config.habitat, "seed"):
            config.habitat.seed = args.seed
        config.habitat.dataset.split = "train"
        config.habitat.dataset.scenes_dir = str(args.data_root / "scenes")
        config.habitat.dataset.data_path = str(
            args.data_root / "datasets/vlnnav/r2r/train/train.json.gz"
        )
        config.habitat.simulator.scene_dataset = str(
            args.data_root / "scenes/mp3d/mp3d.scene_dataset_config.json"
        )
        config.habitat.simulator.turn_angle = 30
        config.habitat.simulator.forward_step_size = 0.25
        config.habitat.task.measurements.success.success_distance = 3.0
        sensors = config.habitat.simulator.agents.main_agent.sim_sensors
        sensors.rgb_sensor.width = args.sensor_size
        sensors.rgb_sensor.height = args.sensor_size
        sensors.rgb_sensor.hfov = int(round(args.rgb_hfov))
        sensors.depth_sensor.width = args.sensor_size
        sensors.depth_sensor.height = args.sensor_size
        sensors.depth_sensor.hfov = int(round(args.rgb_hfov))
        sensors.depth_sensor.normalize_depth = False
        sensors.depth_sensor.max_depth = 5.0
        config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
    environment = habitat.Env(config=config)
    selected = [
        episode
        for index, episode in enumerate(environment.episodes)
        if index % args.num_shards == args.shard_index
    ]
    if args.max_episodes > 0:
        selected = selected[: args.max_episodes]
    if not selected:
        environment.close()
        raise RuntimeError("flywheel shard selected zero train episodes")
    environment.episodes = selected
    return environment


def episode_id(env: Any) -> str:
    return str(env.current_episode.episode_id)


def current_episode_identity(env: Any, observation: Mapping[str, Any]) -> str:
    return canonical_sha(
        {
            "scene_id": str(env.current_episode.scene_id),
            "episode_id": episode_id(env),
            "trajectory_id": str(
                getattr(env.current_episode.instruction, "trajectory_id", "")
            ),
            "instruction": _instruction_text(observation),
        }
    )


def save_correction_sample(
    *,
    args: argparse.Namespace,
    policy: CorrectNavFISPolicy,
    env: Any,
    observation: Mapping[str, Any],
    rgb_history: list[np.ndarray],
    pose_history: list[np.ndarray],
    correction_actions: list[int],
    deviation: dict[str, Any],
    environment_step: int,
    current_pose_c2w: np.ndarray,
    pre_deviation_rgb: np.ndarray,
    correction_trace: list[dict[str, Any]],
) -> dict[str, Any]:
    import torch

    identity = canonical_sha(
        {
            "schema": "nav3r-correctnav-fis-flywheel-sample/v1",
            "seed": args.seed,
            "scene_id": str(env.current_episode.scene_id),
            "episode_id": episode_id(env),
            "trajectory_id": str(
                getattr(env.current_episode.instruction, "trajectory_id", "")
            ),
            "deviation_step": deviation["policy_step"],
            "deviation_action": deviation["model_action"],
            "correction_start_position": np.asarray(current_pose_c2w)[:3, 3].tolist(),
        }
    )
    sample_root = args.artifact_root / f"shard{args.shard_index}of{args.num_shards}" / identity
    if sample_root.exists():
        existing_sample = sample_root / "sample.json"
        if existing_sample.is_file():
            payload = json.loads(existing_sample.read_text(encoding="utf-8"))
            if payload.get("sample_identity") == identity:
                return payload
        raise FileExistsError(f"refusing to overwrite flywheel sample: {sample_root}")
    rgb_root = sample_root / "rgb"
    rgb_root.mkdir(parents=True)
    history = rgb_history[-args.max_history_frames :]
    rgb_paths = []
    for index, image in enumerate(history):
        path = rgb_root / f"{index:05d}.jpg"
        write_rgb(path, image)
        rgb_paths.append(str(path))

    evidence_root = sample_root / "correction_evidence"
    pre_deviation_path = evidence_root / "pre_deviation.jpg"
    correction_start_path = evidence_root / "correction_start.jpg"
    write_rgb(pre_deviation_path, pre_deviation_rgb)
    write_rgb(correction_start_path, _rgb_observation(observation))
    keyframes = [
        {
            "role": "pre_deviation",
            "path": str(pre_deviation_path),
            "allowed_as_action_input": True,
        },
        {
            "role": "correction_start",
            "path": str(correction_start_path),
            "allowed_as_action_input": True,
        },
    ]
    serialized_trace = []
    for index, trace_step in enumerate(correction_trace, start=1):
        after_path = evidence_root / f"correction_after_{index:02d}.jpg"
        write_rgb(after_path, np.asarray(trace_step["rgb_after"], dtype=np.uint8))
        keyframes.append(
            {
                "role": f"correction_after_{index:02d}",
                "path": str(after_path),
                "allowed_as_action_input": False,
            }
        )
        serialized_trace.append(
            {
                key: value
                for key, value in trace_step.items()
                if key != "rgb_after"
            }
            | {"keyframe_path": str(after_path)}
        )
    depth_m = _depth_observation(observation)
    np.savez_compressed(sample_root / "depth_metric.npz", depth_m=depth_m)
    depth_tokens, depth_mask = policy.depth_encoder.encode(depth_m)
    depth_path = sample_root / "depth_tokens.pt"
    torch.save(
        {
            "schema": "nav3r-correctnav-fis-flywheel-depth/v1",
            "tokens": depth_tokens.detach().cpu().to(torch.float16),
            "valid_mask": depth_mask.detach().cpu(),
        },
        depth_path,
    )

    point_result = policy.point_encoder.encode(
        np.stack(history),
        np.stack(pose_history[-args.max_history_frames :]),
    )
    point_path = sample_root / "ptv3_tokens.pt"
    if point_result is None:
        point_available = False
        point_tokens = torch.zeros(1, 1088, dtype=torch.float16)
        point_mask = torch.zeros(1, dtype=torch.bool)
        point_pose = [0.0] * 7
        point_runtime = {"status": "unavailable"}
    else:
        point_available = True
        point_tokens = point_result["tokens"][0].detach().cpu().to(torch.float16)
        point_mask = point_result["valid_mask"][0].detach().cpu().bool()
        point_pose = _pose_vector(point_result["reference_pose"]).astype(float).tolist()
        point_runtime = {"status": "complete", **point_result["runtime"]}
    torch.save(
        {
            "schema": "nav3r-correctnav-fis-flywheel-point/v1",
            "tokens": point_tokens,
            "valid_mask": point_mask,
        },
        point_path,
    )
    current_pose = np.asarray(current_pose_c2w, dtype=np.float32)
    current_episode = env.current_episode
    auxiliary = goal_auxiliary_targets(
        current_pose[:3, 3],
        _pose_vector(current_pose)[3:],
        [goal.position for goal in current_episode.goals],
    )
    action_chunk = list(correction_actions[: args.prediction_horizon])
    action_chunk.extend([0] * (args.prediction_horizon - len(action_chunk)))
    sample = {
        "schema": "nav3r-correctnav-fis-training-sample-ref/v1",
        "sample_identity": identity,
        "episode_identity_sha256": canonical_sha(
            {
                "scene_id": str(env.current_episode.scene_id),
                "episode_id": episode_id(env),
                "instruction": _instruction_text(observation),
            }
        ),
        "episode_id": episode_id(env),
        "trajectory_id": str(
            getattr(env.current_episode.instruction, "trajectory_id", "")
        ),
        "scene_id": str(env.current_episode.scene_id),
        "split": "train",
        "allowed_uses": {
            "gradient_update": True,
            "checkpoint_selection": False,
            "formal_report_only": False,
        },
        "instruction": _instruction_text(observation),
        "step": int(environment_step),
        "frame_count": int(environment_step + 1),
        "rgb_paths": rgb_paths,
        "depth_tokens": str(depth_path),
        "depth_frame_index": 0,
        "depth_time": [
            float(environment_step / args.max_steps),
            0.0,
            float(np.sin(environment_step)),
            float(np.cos(environment_step)),
        ],
        "depth_pose": _pose_vector(current_pose).astype(float).tolist(),
        "point_available": point_available,
        "point_tokens": str(point_path),
        "point_refresh_step": int(environment_step) if point_available else None,
        "point_age": 0 if point_available else None,
        "point_time": [
            float(environment_step / args.max_steps),
            0.0,
            float(np.sin(environment_step)),
            float(np.cos(environment_step)),
        ],
        "point_pose": point_pose,
        "action_labels": action_chunk,
        "oracle_next_action": int(action_chunk[0]),
        "goal_visibility_proxy_label": auxiliary[
            "goal_visibility_proxy_label"
        ],
        "goal_relative_direction_bin": auxiliary[
            "goal_relative_direction_bin"
        ],
        "goal_distance_bin": auxiliary["goal_distance_bin"],
        "goal_auxiliary_contract": auxiliary["contract"],
        "goal_coordinates_exposed_as_model_input": False,
        "future_frame_leakage": False,
        "source": "train_only_on_policy_first_deviation_planner_correction",
        "wrong_action_positive_supervision": False,
        "correction_future_frames_used_as_action_input": False,
        "deviation": deviation,
        "correction_evidence": {
            "keyframes": keyframes,
            "planner_trace": serialized_trace,
            "grounded_qa": {
                "question": "Which planner action should be executed from the correction-start frame?",
                "answer": ACTION_NAMES[int(action_chunk[0])],
                "grounding": "R2R train ShortestPathFollower at the recorded correction-start state",
                "future_keyframes_are_evidence_only": True,
            },
            "landmark_description_policy": (
                "No unverified landmark names are synthesized; the instruction and visual keyframes "
                "are retained for later grounded captioning, and are never used as current-action input."
            ),
        },
        "point_runtime": point_runtime,
    }
    atomic_json(sample_root / "sample.json", sample)
    return sample


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--correctnav-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--vision-tower-path", type=Path, required=True)
    parser.add_argument("--lora-path", type=Path, required=True)
    parser.add_argument("--fis-adapter-path", type=Path, required=True)
    parser.add_argument("--vlnce-root", type=Path, required=True)
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--depth-checkpoint-sha256", required=True)
    parser.add_argument("--zplusm-weights", type=Path, required=True)
    parser.add_argument("--zplusm-weights-sha256", required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint-sha256", required=True)
    parser.add_argument("--point-worker-python", type=Path, required=True)
    parser.add_argument("--point-worker-root", type=Path, required=True)
    parser.add_argument("--sonata-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--habitat-config", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--outcomes-jsonl", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=162)
    parser.add_argument("--max-history-frames", type=int, default=8)
    parser.add_argument("--prediction-horizon", type=int, default=4)
    parser.add_argument("--slow-interval", type=int, default=4)
    parser.add_argument("--confidence-threshold", type=float, default=0.45)
    parser.add_argument("--max-point-age", type=int, default=8)
    parser.add_argument("--sensor-size", type=int, default=384)
    parser.add_argument("--rgb-hfov", type=float, default=120.0)
    parser.add_argument("--max-errors", type=int, default=3)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid shard configuration")
    return args


def main() -> None:
    args = parse_args()
    for path in (args.output_jsonl, args.outcomes_jsonl):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch(exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    import torch
    from habitat.tasks.nav.shortest_path_follower import ShortestPathFollower

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    completed = {
        str(row["episode_identity_sha256"])
        for row in load_jsonl(args.outcomes_jsonl)
        if row.get("status") in {"correction_saved", "no_deviation", "episode_error"}
    }
    correction_identities = {
        str(row["sample_identity"]) for row in load_jsonl(args.output_jsonl)
    }
    env = build_env(args)
    policy = CorrectNavFISPolicy(
        correctnav_root=args.correctnav_root,
        model_path=args.model_path,
        vision_tower_path=args.vision_tower_path,
        lora_path=args.lora_path,
        fis_adapter_path=args.fis_adapter_path,
        vlnce_root=args.vlnce_root,
        depth_checkpoint=args.depth_checkpoint,
        depth_checkpoint_sha256=args.depth_checkpoint_sha256,
        zplusm_weights=args.zplusm_weights,
        zplusm_weights_sha256=args.zplusm_weights_sha256,
        sonata_checkpoint=args.sonata_checkpoint,
        sonata_checkpoint_sha256=args.sonata_checkpoint_sha256,
        slow_interval=args.slow_interval,
        confidence_threshold=args.confidence_threshold,
        max_point_age=args.max_point_age,
        max_steps=args.max_steps,
        prediction_horizon=args.prediction_horizon,
        sensor_size=args.sensor_size,
        point_worker_python=args.point_worker_python,
        point_worker_root=args.point_worker_root,
        repo_root=REPO,
        sonata_root=args.sonata_root,
    )
    corrections = no_deviation = errors = 0
    try:
        for _ in range(env.number_of_episodes):
            observation = env.reset()
            current_episode_id = episode_id(env)
            episode_identity = current_episode_identity(env, observation)
            if episode_identity in completed:
                continue
            policy.reset_episode()
            follower = ShortestPathFollower(env.sim, 1.0, False)
            rgb_history = [_rgb_observation(observation)]
            pose_history = [_sensor_pose_c2w(env)]
            outcome: dict[str, Any] | None = None
            try:
                saved = False
                for policy_step in range(args.max_steps):
                    if env.episode_over:
                        break
                    start = max(0, len(rgb_history) - args.max_history_frames)
                    policy_result = policy.predict(
                        images_rgb=np.stack(rgb_history[start:]),
                        instruction=_instruction_text(observation),
                        prediction_horizon=args.prediction_horizon,
                        depth_m=_depth_observation(observation),
                        current_pose_c2w=pose_history[-1],
                        history_poses_c2w=np.stack(pose_history[start:]),
                        step_index=policy_step,
                    )
                    model_action = str(policy_result["actions"][0])
                    goal = env.current_episode.goals[0].position
                    teacher_before = follower.get_next_action(goal)
                    teacher_before = 0 if teacher_before is None else int(teacher_before)
                    model_action_id = ACTION_TO_HABITAT[model_action]
                    if model_action_id == teacher_before:
                        observation = env.step(model_action_id)
                        if not env.episode_over:
                            rgb_history.append(_rgb_observation(observation))
                            pose_history.append(_sensor_pose_c2w(env))
                        continue

                    deviation = {
                        "policy_step": policy_step,
                        "model_action": model_action,
                        "model_action_id": model_action_id,
                        "oracle_action_before_deviation": teacher_before,
                        "model_confidence": policy_result.get("confidence"),
                        "slow_refresh": policy_result.get("slow_refresh"),
                        "slow_refresh_reasons": policy_result.get("slow_refresh_reasons"),
                        "wrong_stop_executed": False,
                        "model_action_executed": model_action_id != 0,
                    }
                    pre_deviation_rgb = rgb_history[-1].copy()
                    environment_step = policy_step
                    if model_action_id != 0:
                        observation = env.step(model_action_id)
                        environment_step += 1
                        if not env.episode_over:
                            rgb_history.append(_rgb_observation(observation))
                            pose_history.append(_sensor_pose_c2w(env))
                    if env.episode_over:
                        outcome = {
                            "status": "episode_error",
                            "episode_id": current_episode_id,
                            "episode_identity_sha256": episode_identity,
                            "reason": "episode_ended_immediately_after_nonstop_deviation",
                            "deviation": deviation,
                        }
                        errors += 1
                        break

                    correction_actions = []
                    correction_trace = []
                    correction_observation = observation
                    correction_pose = pose_history[-1]
                    for _correction_step in range(args.prediction_horizon):
                        action = follower.get_next_action(goal)
                        action = 0 if action is None else int(action)
                        correction_actions.append(action)
                        if action == 0:
                            break
                        metrics_before = env.get_metrics()
                        distance_before = float(metrics_before["distance_to_goal"])
                        pose_before = _sensor_pose_c2w(env)
                        observation = env.step(action)
                        metrics_after = env.get_metrics()
                        correction_trace.append(
                            {
                                "correction_step": len(correction_trace),
                                "action_id": action,
                                "action": ACTION_NAMES[action],
                                "pose_before": _pose_vector(pose_before).astype(float).tolist(),
                                "pose_after": _pose_vector(_sensor_pose_c2w(env)).astype(float).tolist(),
                                "distance_to_goal_before_m": distance_before,
                                "distance_to_goal_after_m": float(metrics_after["distance_to_goal"]),
                                "rgb_after": _rgb_observation(observation),
                            }
                        )
                        if env.episode_over:
                            break
                    sample = save_correction_sample(
                        args=args,
                        policy=policy,
                        env=env,
                        observation=correction_observation,
                        rgb_history=rgb_history,
                        pose_history=pose_history,
                        correction_actions=correction_actions,
                        deviation=deviation,
                        environment_step=environment_step,
                        current_pose_c2w=correction_pose,
                        pre_deviation_rgb=pre_deviation_rgb,
                        correction_trace=correction_trace,
                    )
                    if sample["sample_identity"] not in correction_identities:
                        append_jsonl(args.output_jsonl, sample)
                        correction_identities.add(sample["sample_identity"])
                    outcome = {
                        "status": "correction_saved",
                        "episode_id": current_episode_id,
                        "episode_identity_sha256": episode_identity,
                        "sample_identity": sample["sample_identity"],
                        "deviation": deviation,
                    }
                    corrections += 1
                    saved = True
                    break
                else:
                    saved = False
                if not saved and outcome is None:
                    outcome = {
                        "status": "no_deviation",
                        "episode_id": current_episode_id,
                        "episode_identity_sha256": episode_identity,
                    }
                    no_deviation += 1
            except Exception as error:
                errors += 1
                outcome = {
                    "status": "episode_error",
                    "episode_id": current_episode_id,
                    "episode_identity_sha256": episode_identity,
                    "error_type": type(error).__name__,
                    "error": str(error),
                    "traceback": traceback.format_exc(),
                }
            if outcome is None:
                raise RuntimeError("flywheel episode produced no terminal outcome")
            append_jsonl(args.outcomes_jsonl, outcome)
            print(json.dumps(outcome, ensure_ascii=False), flush=True)
            if errors >= args.max_errors:
                raise RuntimeError(f"flywheel collection stopped after {errors} errors")
    finally:
        policy.close()
        env.close()
    outcome_rows = load_jsonl(args.outcomes_jsonl)
    outcome_identities = [str(row["episode_identity_sha256"]) for row in outcome_rows]
    if len(set(outcome_identities)) != len(outcome_identities):
        raise RuntimeError("flywheel outcomes contain duplicate episode identities")
    total_corrections = sum(row.get("status") == "correction_saved" for row in outcome_rows)
    total_no_deviation = sum(row.get("status") == "no_deviation" for row in outcome_rows)
    total_errors = sum(row.get("status") == "episode_error" for row in outcome_rows)
    result_status = "complete" if total_errors == 0 else "failed"
    atomic_json(
        args.result_json,
        {
            "schema": "nav3r-correctnav-fis-flywheel-collection/v1",
            "status": result_status,
            "split": "train",
            "val_seen_loaded": False,
            "val_unseen_loaded": False,
            "seed": args.seed,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "episode_count": len(outcome_rows),
            "correction_samples": total_corrections,
            "episodes_without_deviation": total_no_deviation,
            "episode_errors": total_errors,
            "slow_interval": args.slow_interval,
            "confidence_threshold": args.confidence_threshold,
            "max_point_age": args.max_point_age,
            "lora_path": str(args.lora_path.resolve()),
            "fis_adapter_path": str(args.fis_adapter_path.resolve()),
            "wrong_action_positive_supervision": False,
            "future_frame_leakage": False,
            "correction_future_frames_used_as_action_input": False,
            "output_jsonl": str(args.output_jsonl.resolve()),
            "outcomes_jsonl": str(args.outcomes_jsonl.resolve()),
        },
    )
    if total_errors:
        raise RuntimeError(
            f"flywheel shard retains {total_errors} episode errors; correction data is rejected"
        )


if __name__ == "__main__":
    main()
