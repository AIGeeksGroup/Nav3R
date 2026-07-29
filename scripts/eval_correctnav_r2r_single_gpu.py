#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nav3r.navigation.correctnav_policy import CorrectNavPolicy
from nav3r.navigation.r2r_closed_loop import (
    POLICY_MODES,
    EpisodeSettings,
    run_r2r_episode,
    summarize_episode_records,
)
from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider


def _existing_records(path: Path) -> list[Dict[str, Any]]:
    if not path.exists():
        return []
    records: list[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSONL at {path}:{line_number}: {exc}"
                ) from exc
    return records


def _append_record(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _write_json_atomic(path: Path, payload: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _episode_id(env: Any, observation: Dict[str, Any]) -> str:
    episode = getattr(env, "current_episode", None)
    value = getattr(episode, "episode_id", None)
    if value is not None:
        return str(value)
    instruction = observation.get("instruction", {})
    if isinstance(instruction, dict):
        trajectory = instruction.get("trajectory_id")
        if trajectory is not None:
            return str(trajectory)
    raise ValueError("Habitat episode has no stable episode_id")


def _required_paths(args: argparse.Namespace) -> Iterable[tuple[str, Path]]:
    data_root = args.data_root.resolve()
    yield "CorrectNav source", args.correctnav_root.resolve()
    yield "CorrectNav model", args.model_path.resolve()
    yield (
        "R2R-CE episodes",
        data_root
        / "datasets"
        / "vlnnav"
        / "r2r"
        / args.split
        / f"{args.split}.json.gz",
    )
    yield (
        "MP3D scene dataset config",
        data_root / "scenes" / "mp3d" / "mp3d.scene_dataset_config.json",
    )
    if args.policy_mode == "single1_zplusm":
        yield "zplusm weights", args.zplusm_weights.resolve()
        yield "MVSplat checkpoint", args.mvsplat_checkpoint.resolve()
        yield "MVSplat encoder config", args.mvsplat_config.resolve()


def _validate_paths(args: argparse.Namespace) -> Dict[str, str]:
    resolved: Dict[str, str] = {}
    missing: list[str] = []
    for label, path in _required_paths(args):
        resolved[label] = str(path)
        if not path.exists():
            missing.append(f"{label}: {path}")
    habitat_config = args.habitat_config.resolve()
    resolved["Habitat R2R config"] = str(habitat_config)
    if not habitat_config.exists():
        missing.append(f"Habitat R2R config: {habitat_config}")
    if missing:
        raise FileNotFoundError(
            "Missing required evaluation inputs:\n- " + "\n- ".join(missing)
        )
    return resolved


def _build_habitat_env(args: argparse.Namespace):
    correctnav_root = str(args.correctnav_root.resolve())
    if correctnav_root not in sys.path:
        sys.path.insert(0, correctnav_root)

    import habitat
    from habitat.config.read_write import read_write

    from config_utils import r2r_w_config

    config = r2r_w_config(
        path=str(args.habitat_config.resolve()),
        stage=args.split,
        img_size=int(args.sensor_size),
    )
    data_root = args.data_root.resolve()
    with read_write(config):
        config.habitat.dataset.split = args.split
        config.habitat.dataset.scenes_dir = str(data_root / "scenes")
        config.habitat.dataset.data_path = str(
            data_root
            / "datasets"
            / "vlnnav"
            / "r2r"
            / args.split
            / f"{args.split}.json.gz"
        )
        config.habitat.simulator.scene_dataset = str(
            data_root / "scenes" / "mp3d" / "mp3d.scene_dataset_config.json"
        )
        config.habitat.simulator.turn_angle = 30
        config.habitat.simulator.forward_step_size = 0.25
        config.habitat.task.measurements.success.success_distance = float(
            args.success_distance
        )
        main_agent = config.habitat.simulator.agents.main_agent
        main_agent.sim_sensors.rgb_sensor.width = int(args.sensor_size)
        main_agent.sim_sensors.rgb_sensor.height = int(args.sensor_size)
        main_agent.sim_sensors.rgb_sensor.hfov = float(args.rgb_hfov)
        main_agent.sim_sensors.depth_sensor.width = int(args.sensor_size)
        main_agent.sim_sensors.depth_sensor.height = int(args.sensor_size)
        main_agent.sim_sensors.depth_sensor.normalize_depth = False
        main_agent.sim_sensors.depth_sensor.max_depth = 5.0
        if hasattr(config.habitat.simulator, "habitat_sim_v0"):
            config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
    return habitat.Env(config=config)


def _summary_payload(
    *,
    args: argparse.Namespace,
    records: list[Dict[str, Any]],
    paths: Dict[str, str],
    target_episodes: int,
) -> Dict[str, Any]:
    return {
        "schema": "nav3r-r2r-summary/v1",
        "policy_mode": args.policy_mode,
        "split": args.split,
        "target_episodes": int(target_episodes),
        "protocol": {
            "official_source": "CorrectNav/eval_vln_r2r_6.py",
            "forward_step_m": 0.25,
            "turn_angle_deg": 30,
            "success_distance_m": float(args.success_distance),
            "prediction_horizon": int(args.prediction_horizon),
            "execution_chunk": (
                4 if args.policy_mode == "official4" else 1
            ),
            "max_steps": int(args.max_steps),
            "sensor_size": int(args.sensor_size),
            "rgb_hfov": float(args.rgb_hfov),
            "resume_safe_jsonl": True,
            "single_gpu": True,
        },
        "paths": paths,
        "metrics": summarize_episode_records(records),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate CorrectNav and the zplusm safety gate on one GPU with "
            "resume-safe R2R-CE output."
        )
    )
    parser.add_argument("--policy-mode", choices=POLICY_MODES, required=True)
    parser.add_argument("--correctnav-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--habitat-config", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--max-errors", type=int, default=3)
    parser.add_argument("--prediction-horizon", type=int, default=6)
    parser.add_argument("--max-history-frames", type=int, default=12)
    parser.add_argument("--max-reconstruction-frames", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=162)
    parser.add_argument("--success-distance", type=float, default=3.0)
    parser.add_argument("--sensor-size", type=int, default=1024)
    parser.add_argument("--rgb-hfov", type=float, default=120.0)
    parser.add_argument("--device-map", default="auto")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--zplusm-weights", type=Path)
    parser.add_argument("--mvsplat-checkpoint", type=Path)
    parser.add_argument("--mvsplat-config", type=Path)
    parser.add_argument("--zplusm-device", default="cuda:0")
    parser.add_argument("--zplusm-max-pairs", type=int, default=6)
    args = parser.parse_args()
    if args.policy_mode == "single1_zplusm":
        required = (
            args.zplusm_weights,
            args.mvsplat_checkpoint,
            args.mvsplat_config,
        )
        if any(value is None for value in required):
            parser.error(
                "single1_zplusm requires --zplusm-weights, "
                "--mvsplat-checkpoint, and --mvsplat-config"
            )
    return args


def main() -> None:
    args = _parse_args()
    paths = _validate_paths(args)
    if args.validate_only:
        print(json.dumps({"status": "valid", "paths": paths}, indent=2))
        return

    if args.no_resume and args.output_jsonl.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {args.output_jsonl}"
        )
    existing = [] if args.no_resume else _existing_records(args.output_jsonl)
    completed_ids = {
        str(record["episode_id"])
        for record in existing
        if record.get("status") == "complete"
    }
    error_count = sum(record.get("status") == "error" for record in existing)

    env = _build_habitat_env(args)
    total_available = int(getattr(env, "number_of_episodes", 0))
    target_episodes = (
        min(int(args.max_episodes), total_available)
        if args.max_episodes > 0
        else total_available
    )
    if target_episodes < 1:
        raise RuntimeError("Habitat reported zero R2R-CE episodes")

    semantic_policy = CorrectNavPolicy(
        correctnav_root=args.correctnav_root,
        model_path=args.model_path,
        device_map=args.device_map,
        max_new_tokens=args.max_new_tokens,
    )
    geometry_provider = None
    if args.policy_mode == "single1_zplusm":
        geometry_provider = ZPlusMGeometryProvider(
            weights_path=args.zplusm_weights,
            mvsplat_checkpoint=args.mvsplat_checkpoint,
            mvsplat_encoder_config=args.mvsplat_config,
            device=args.zplusm_device,
            max_pairs=args.zplusm_max_pairs,
        )

    settings = EpisodeSettings(
        policy_mode=args.policy_mode,
        prediction_horizon=args.prediction_horizon,
        max_history_frames=args.max_history_frames,
        max_reconstruction_frames=args.max_reconstruction_frames,
        max_steps=args.max_steps,
        success_distance_m=args.success_distance,
    )
    summary_path = args.output_jsonl.with_suffix(".summary.json")

    try:
        for _ in range(target_episodes):
            observation = env.reset()
            episode_id = _episode_id(env, observation)
            if episode_id in completed_ids:
                continue
            try:
                record = run_r2r_episode(
                    env=env,
                    initial_observation=observation,
                    semantic_policy=semantic_policy,
                    settings=settings,
                    geometry_provider=geometry_provider,
                    episode_id=episode_id,
                )
            except Exception as exc:
                error_count += 1
                record = {
                    "schema": "nav3r-r2r-episode/v1",
                    "status": "error",
                    "episode_id": episode_id,
                    "policy_mode": args.policy_mode,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "traceback": traceback.format_exc(),
                }
            _append_record(args.output_jsonl, record)
            existing.append(record)
            _write_json_atomic(
                summary_path,
                _summary_payload(
                    args=args,
                    records=existing,
                    paths=paths,
                    target_episodes=target_episodes,
                ),
            )
            metrics = summarize_episode_records(existing)
            print(
                json.dumps(
                    {
                        "latest_episode": episode_id,
                        "latest_status": record["status"],
                        **metrics,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
            if error_count >= int(args.max_errors):
                raise RuntimeError(
                    f"Stopped after {error_count} episode errors; inspect "
                    f"{args.output_jsonl}"
                )
    finally:
        env.close()


if __name__ == "__main__":
    main()
