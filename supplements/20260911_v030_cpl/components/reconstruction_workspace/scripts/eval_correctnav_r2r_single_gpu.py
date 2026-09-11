#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import sys
import traceback
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from nav3r.navigation.correctnav_policy import CorrectNavPolicy
from nav3r.navigation.correctnav_fis_policy import CorrectNavFISPolicy
from nav3r.navigation.r2r_closed_loop import (
    POLICY_MODES,
    EpisodeSettings,
    VLNCE_FASTDTW_RADIUS,
    VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
    VLNCE_FASTDTW_VERSION,
    VLNCE_NDTW_BACKEND,
    run_r2r_episode,
    summarize_episode_records,
)
from nav3r.navigation.zplusm_geometry import ZPlusMGeometryProvider


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"frozen directory is empty: {root}")
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(bytes.fromhex(_file_sha256(path)))
    return digest.hexdigest()


def _canonical_json_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _evaluation_attestation(args: argparse.Namespace) -> dict[str, Any]:
    official_profile = args.policy_mode == "official4"
    payload: dict[str, Any] = {
        "split": args.split,
        "policy_mode": args.policy_mode,
        "group_label": args.group_label or args.policy_mode,
        "model_seed": int(args.seed),
        "evaluation_seed": int(args.evaluation_seed),
        "fis_ablation": args.fis_ablation,
        "num_shards": int(args.num_shards),
        "prediction_horizon": int(args.prediction_horizon),
        "execution_chunk": 4 if official_profile else 1,
        "max_history_frames": int(args.max_history_frames),
        "history_sampling_profile": (
            "correctnav_eval_vln_r2r_6_np_linspace_dtype_int"
            if official_profile
            else "rolling_recent"
        ),
        "max_reconstruction_frames": int(args.max_reconstruction_frames),
        "max_steps": int(args.max_steps),
        "success_distance_m": float(args.success_distance),
        "safety_margin_m": float(args.safety_margin),
        "sensor_size": int(args.sensor_size),
        "rgb_hfov_deg": float(args.rgb_hfov),
        "slow_interval": int(args.slow_interval),
        "confidence_threshold": float(args.confidence_threshold),
        "max_point_age": int(args.max_point_age),
        "memory_tokens": int(args.memory_tokens),
        "max_new_tokens": int(args.max_new_tokens),
        "prompt_profile": (
            "correctnav_eval_vln_r2r_6" if official_profile else "paired_fis"
        ),
        "rgb_preprocess_profile": (
            "correctnav_eval_vln_r2r_6_bgr2rgb_cv2_384"
            if official_profile
            else "habitat_rgb_native"
        ),
        "semantic_pixel_dtype": (
            "torch.float16" if official_profile else "torch.bfloat16"
        ),
        "generation_cuda_autocast": bool(official_profile),
        "action_decoder": (
            "fis_fast_action_head"
            if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}
            else "correctnav_autoregressive_text"
        ),
        "action_parser_profile": (
            "fis_fast_action_head_argmax"
            if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}
            else "correctnav_eval_vln_r2r_6_first_four_csv_fields"
            if official_profile
            else "nav3r_global_regex_limit_prediction_horizon"
        ),
        "effective_max_new_tokens": (
            None
            if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}
            else int(args.max_new_tokens)
        ),
        "attention_implementation": "sdpa",
        "official_reference_attention_implementation": (
            "flash_attention_2" if official_profile else None
        ),
        "attention_backend_deviation_reason": (
            "flash_attn_not_installed_in_fixed_remote_environment"
            if official_profile
            else None
        ),
        "repeatability_max_abs_logit_drift": float(
            args.repeatability_max_abs_logit_drift
        ),
        "ndtw_reference_source": "r2r_v1_3_episode_reference_path",
        "ndtw_trajectory_sampling": "habitat_agent_position_initial_and_changed_steps",
        "ndtw_distance": "euclidean_l2",
        "ndtw_backend": VLNCE_NDTW_BACKEND,
        "ndtw_fastdtw_version": VLNCE_FASTDTW_VERSION,
        "ndtw_fastdtw_radius": VLNCE_FASTDTW_RADIUS,
        "ndtw_fastdtw_source_archive_sha256": (
            VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
        ),
        "ndtw_success_distance_m": float(args.success_distance),
        "source_sha256": {
            "evaluator": _file_sha256(Path(__file__)),
            "closed_loop": _file_sha256(
                REPO_ROOT / "nav3r/navigation/r2r_closed_loop.py"
            ),
            "correctnav_policy": _file_sha256(
                REPO_ROOT / "nav3r/navigation/correctnav_policy.py"
            ),
            "correctnav_bridge": _file_sha256(
                REPO_ROOT / "nav3r/integration/correctnav_bridge.py"
            ),
            "fis_policy": _file_sha256(
                REPO_ROOT / "nav3r/navigation/correctnav_fis_policy.py"
            ),
            "correctnav_official_evaluator": _file_sha256(
                args.correctnav_root.resolve() / "eval_vln_r2r_6.py"
            ),
        },
    }
    if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}:
        payload["checkpoint_sha256"] = {
            "lora_tree": _tree_sha256(args.lora_path.resolve()),
            "fis_adapter": _file_sha256(args.fis_adapter_path.resolve()),
        }
    return {"payload": payload, "sha256": _canonical_json_sha(payload)}


def _verify_frozen_record(
    label: str,
    record: Mapping[str, Any],
    *,
    requested_path: Path | None = None,
) -> Path:
    frozen_path = Path(str(record.get("path", ""))).resolve()
    if requested_path is not None and frozen_path != requested_path.resolve():
        raise RuntimeError(
            f"{label} path differs from freeze: {requested_path.resolve()} != {frozen_path}"
        )
    if not frozen_path.exists():
        raise FileNotFoundError(f"frozen {label} is missing: {frozen_path}")
    kind = record.get("kind")
    if kind == "file":
        actual = _file_sha256(frozen_path)
        expected = record.get("sha256")
    elif kind == "directory":
        actual = _tree_sha256(frozen_path)
        expected = record.get("tree_sha256")
    else:
        raise RuntimeError(f"frozen {label} has invalid kind: {kind}")
    if actual != expected:
        raise RuntimeError(f"frozen {label} digest changed: {actual} != {expected}")
    return frozen_path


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


def _episode_metadata(env: Any, observation: Dict[str, Any]) -> Dict[str, Any]:
    episode = getattr(env, "current_episode", None)
    instruction = getattr(episode, "instruction", None)
    trajectory_id = getattr(episode, "trajectory_id", None)
    if trajectory_id is None and instruction is not None:
        trajectory_id = getattr(instruction, "trajectory_id", None)
    rotation = getattr(episode, "start_rotation", None)
    if rotation is None:
        rotation_values = None
    elif all(hasattr(rotation, name) for name in ("x", "y", "z", "w")):
        rotation_values = [
            float(rotation.x),
            float(rotation.y),
            float(rotation.z),
            float(rotation.w),
        ]
    else:
        rotation_values = [float(value) for value in rotation]
    goal_positions = []
    for goal in getattr(episode, "goals", []) or []:
        position = getattr(goal, "position", None)
        if position is not None:
            goal_positions.append([float(value) for value in position])
    reference_path = getattr(episode, "reference_path", None)
    if reference_path is None:
        raise RuntimeError("R2R episode metadata omits reference_path required for nDTW")
    reference_positions = [
        [float(value) for value in position] for position in reference_path
    ]
    if not reference_positions:
        raise RuntimeError("R2R episode reference_path is empty")
    return {
        "scene_id": str(getattr(episode, "scene_id", "")),
        "trajectory_id": str(trajectory_id or ""),
        "start_position": [
            float(value) for value in getattr(episode, "start_position", [])
        ],
        "start_rotation": rotation_values,
        "goal_positions": goal_positions,
        "reference_path": reference_positions,
        "instruction_at_reset": (
            str(observation.get("instruction", {}).get("text", ""))
            if isinstance(observation.get("instruction"), dict)
            else str(observation.get("instruction", ""))
        ),
    }


def _resume_identity(record: Mapping[str, Any]) -> str:
    payload = {
        "scene_id": str(record.get("scene_id", "")),
        "episode_id": str(record["episode_id"]),
        "trajectory_id": str(record.get("trajectory_id", "")),
        "start_position": record.get("start_position"),
        "start_rotation": record.get("start_rotation"),
        "instruction": str(
            record.get("instruction_at_reset", record.get("instruction", ""))
        ),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def _evaluation_episode_target(env: Any, max_episodes: int) -> int:
    """Return the post-sharding episode target exposed by the live environment."""
    episodes = getattr(env, "episodes", None)
    if episodes is not None:
        available = len(episodes)
    else:
        available = int(getattr(env, "number_of_episodes", 0))
    if available < 1:
        raise RuntimeError("Habitat reported zero R2R-CE episodes after sharding")
    return min(int(max_episodes), available) if int(max_episodes) > 0 else available


def _validated_resume_identities(
    records: Iterable[Mapping[str, Any]],
) -> set[str]:
    identities: set[str] = set()
    for position, record in enumerate(records, start=1):
        status = record.get("status")
        if status == "error":
            raise RuntimeError(
                "resume output contains a prior episode error; retain the evidence "
                "and start a clean trial after fixing the mechanical failure"
            )
        if status != "complete":
            raise RuntimeError(
                f"resume output contains a non-terminal record at line {position}"
            )
        identity = _resume_identity(record)
        if record.get("paired_identity_sha256") != identity:
            raise RuntimeError(
                f"resume paired identity digest mismatch at line {position}"
            )
        if identity in identities:
            raise RuntimeError(
                f"resume output contains duplicate paired identity at line {position}: "
                f"{identity}"
            )
        identities.add(identity)
    return identities


def _register_completed_identity(identities: set[str], identity: str) -> None:
    if identity in identities:
        raise RuntimeError(
            f"evaluation attempted to append a duplicate paired identity: {identity}"
        )
    identities.add(identity)


def _validate_evaluation_coverage(
    *, completed_ids: set[str], record_count: int, target_episodes: int,
    error_count: int,
) -> None:
    if error_count != 0:
        raise RuntimeError(f"evaluation retained {error_count} episode errors")
    if len(completed_ids) != target_episodes:
        raise RuntimeError(
            "evaluation shard unique coverage mismatch: "
            f"{len(completed_ids)}/{target_episodes}"
        )
    if record_count != target_episodes:
        raise RuntimeError(
            "evaluation shard record count differs from its unique coverage: "
            f"{record_count}/{target_episodes}"
        )


def _required_paths(args: argparse.Namespace) -> Iterable[tuple[str, Path]]:
    data_root = args.data_root.resolve()
    yield "CorrectNav source", args.correctnav_root.resolve()
    yield "CorrectNav model", args.model_path.resolve()
    if args.vision_tower_path is not None:
        yield "CorrectNav SigLIP vision tower", args.vision_tower_path.resolve()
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
    if args.policy_mode in {"single1_zplusm", "fis_single1_zplusm"}:
        yield "zplusm weights", args.zplusm_weights.resolve()
        yield "MVSplat checkpoint", args.mvsplat_checkpoint.resolve()
        yield "MVSplat encoder config", args.mvsplat_config.resolve()
    if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}:
        yield "FIS LoRA", args.lora_path.resolve()
        yield "FIS adapter", args.fis_adapter_path.resolve()
        yield "VLN-CE source", args.vlnce_root.resolve()
        yield "DD-PPO depth checkpoint", args.depth_checkpoint.resolve()
        yield "Sonata checkpoint", args.sonata_checkpoint.resolve()
        yield "zplusm weights", args.zplusm_weights.resolve()
        yield "PTv3 worker Python", args.point_worker_python.resolve()
        yield "Sonata source", args.sonata_root.resolve()
    if args.frozen_config_json is not None:
        yield "frozen val_seen configuration", args.frozen_config_json.resolve()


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
    if args.formal:
        frozen = json.loads(args.frozen_config_json.read_text(encoding="utf-8"))
        frozen_config_sha256 = _file_sha256(args.frozen_config_json)
        if frozen.get("status") != "frozen":
            raise RuntimeError("formal configuration is not marked frozen")
        if frozen.get("selection_split") != "val_seen":
            raise RuntimeError("formal configuration was not selected on val_seen")
        if frozen.get("val_unseen_used_for_selection") is not False:
            raise RuntimeError("frozen configuration does not explicitly forbid val_unseen selection")
        settings = frozen.get("settings", {})
        expected = {
            "evaluation_seed": int(args.evaluation_seed),
            "prediction_horizon": int(args.prediction_horizon),
            "max_history_frames": int(args.max_history_frames),
            "max_reconstruction_frames": int(args.max_reconstruction_frames),
            "max_steps": int(args.max_steps),
            "success_distance_m": float(args.success_distance),
            "sensor_size": int(args.sensor_size),
            "rgb_hfov_deg": float(args.rgb_hfov),
            "forward_step_m": 0.25,
            "turn_angle_deg": 30,
            "video_fps": int(args.video_fps),
            "execution_chunk": 1,
            "safety_margin_m": float(args.safety_margin),
            "slow_interval": int(args.slow_interval),
            "confidence_threshold": float(args.confidence_threshold),
            "max_point_age": int(args.max_point_age),
            "memory_tokens": int(args.memory_tokens),
            "repeatability_max_abs_logit_drift": float(
                args.repeatability_max_abs_logit_drift
            ),
            "ndtw_reference_source": "r2r_v1_3_episode_reference_path",
            "ndtw_trajectory_sampling": (
                "habitat_agent_position_initial_and_changed_steps"
            ),
            "ndtw_distance": "euclidean_l2",
            "ndtw_backend": VLNCE_NDTW_BACKEND,
            "ndtw_fastdtw_version": VLNCE_FASTDTW_VERSION,
            "ndtw_fastdtw_radius": VLNCE_FASTDTW_RADIUS,
            "ndtw_fastdtw_source_archive_sha256": (
                VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
            ),
            "ndtw_success_distance_m": float(args.success_distance),
        }
        mismatch = {
            key: {"frozen": settings.get(key), "requested": value}
            for key, value in expected.items()
            if settings.get(key) != value
        }
        if mismatch:
            raise RuntimeError(f"formal arguments differ from frozen val_seen settings: {mismatch}")
        group_label = str(args.group_label).upper()
        if group_label not in {"G0", "G1", "G2", "G3"}:
            raise RuntimeError("formal group label must be exactly G0/G1/G2/G3")
        frozen_group = frozen.get("formal_groups", {}).get(group_label)
        if frozen_group is None:
            raise RuntimeError(f"frozen configuration omits formal group {group_label}")
        if frozen_group.get("policy_mode") != args.policy_mode:
            raise RuntimeError(
                f"{group_label} policy mode differs from freeze: "
                f"{args.policy_mode} != {frozen_group.get('policy_mode')}"
            )
        allowed_seeds = frozen_group.get("seeds", [frozen_group.get("seed")])
        if int(args.seed) not in allowed_seeds:
            raise RuntimeError(f"seed {args.seed} is not frozen for formal group {group_label}")

        preparation = frozen.get("preparation_manifest", {})
        preparation_path = Path(str(preparation.get("path", ""))).resolve()
        if not preparation_path.is_file():
            raise FileNotFoundError(f"frozen preparation manifest missing: {preparation_path}")
        preparation_actual = _file_sha256(preparation_path)
        if preparation_actual != preparation.get("sha256"):
            raise RuntimeError("preparation manifest changed after formal freeze")
        asset_audit_path = _verify_frozen_record(
            "pre-freeze formal asset audit", frozen.get("asset_audit", {})
        )
        asset_audit = json.loads(asset_audit_path.read_text(encoding="utf-8"))
        asset_snapshot = asset_audit.get("snapshot")
        if (
            asset_audit.get("status") != "complete"
            or asset_audit.get("comparison", {}).get("status")
            != "pre_freeze_snapshot"
            or not isinstance(asset_snapshot, dict)
            or _canonical_json_sha(asset_snapshot)
            != asset_audit.get("snapshot_sha256")
            or asset_audit.get("snapshot_sha256")
            != frozen.get("asset_snapshot_sha256")
        ):
            raise RuntimeError("frozen formal asset audit is invalid")
        for relative, source_record in frozen.get("source_code", {}).items():
            _verify_frozen_record(f"source code {relative}", source_record)
        if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}:
            frozen_seed = frozen.get("checkpoints", {}).get(str(args.seed))
            if frozen_seed is None:
                raise RuntimeError(f"frozen configuration has no seed {args.seed} checkpoint")
            requested_paths = {
                "lora": args.lora_path.resolve(),
                "fis_adapter": args.fis_adapter_path.resolve(),
            }
            checkpoint_mismatch = {
                name: {
                    "frozen": frozen_seed.get(name, {}).get("path"),
                    "requested": str(path),
                }
                for name, path in requested_paths.items()
                if frozen_seed.get(name, {}).get("path") != str(path)
            }
            if checkpoint_mismatch:
                raise RuntimeError(
                    f"formal checkpoint paths differ from frozen selection: {checkpoint_mismatch}"
                )
            for name, path in requested_paths.items():
                _verify_frozen_record(
                    f"seed{args.seed} {name}", frozen_seed[name], requested_path=path
                )
            _verify_frozen_record(
                f"seed{args.seed} training result", frozen_seed["training_result"]
            )
        args._formal_attestation = {
            "frozen_config_sha256": frozen_config_sha256,
            "group_label": group_label,
            "seed": int(args.seed),
            "evaluation_seed": int(args.evaluation_seed),
            "policy_mode": args.policy_mode,
            "preparation_manifest_sha256": preparation_actual,
            "asset_audit_sha256": _file_sha256(asset_audit_path),
            "asset_snapshot_sha256": asset_audit["snapshot_sha256"],
        }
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
        if hasattr(config.habitat, "seed"):
            config.habitat.seed = int(args.evaluation_seed)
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
        main_agent.sim_sensors.rgb_sensor.hfov = int(round(args.rgb_hfov))
        main_agent.sim_sensors.depth_sensor.width = int(args.sensor_size)
        main_agent.sim_sensors.depth_sensor.height = int(args.sensor_size)
        main_agent.sim_sensors.depth_sensor.normalize_depth = False
        main_agent.sim_sensors.depth_sensor.max_depth = 5.0
        if hasattr(config.habitat.simulator, "habitat_sim_v0"):
            config.habitat.simulator.habitat_sim_v0.gpu_device_id = 0
    environment = habitat.Env(config=config)
    if args.num_shards > 1:
        selected = [
            episode
            for index, episode in enumerate(environment.episodes)
            if index % args.num_shards == args.shard_index
        ]
        if not selected:
            environment.close()
            raise RuntimeError("evaluation shard selected zero episodes")
        environment.episodes = selected
    return environment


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
            "safety_margin_m": float(args.safety_margin),
            "prediction_horizon": int(args.prediction_horizon),
            "execution_chunk": (
                4 if args.policy_mode == "official4" else 1
            ),
            "max_new_tokens": int(args.max_new_tokens),
            "prompt_profile": (
                "correctnav_eval_vln_r2r_6"
                if args.policy_mode == "official4"
                else "paired_fis"
            ),
            "rgb_preprocess_profile": (
                "correctnav_eval_vln_r2r_6_bgr2rgb_cv2_384"
                if args.policy_mode == "official4"
                else "habitat_rgb_native"
            ),
            "semantic_pixel_dtype": (
                "torch.float16"
                if args.policy_mode == "official4"
                else "torch.bfloat16"
            ),
            "generation_cuda_autocast": args.policy_mode == "official4",
            "max_steps": int(args.max_steps),
            "sensor_size": int(args.sensor_size),
            "rgb_hfov": float(args.rgb_hfov),
            "resume_safe_jsonl": True,
            "single_gpu": True,
            "video_root": str(args.video_root.resolve()) if args.video_root else None,
            "video_fps": int(args.video_fps),
            "num_shards": int(args.num_shards),
            "shard_index": int(args.shard_index),
            "seed": int(args.seed),
            "model_seed": int(args.seed),
            "evaluation_seed": int(args.evaluation_seed),
            "group_label": args.group_label,
            "formal": bool(args.formal),
            "fis_ablation": args.fis_ablation,
            "repeatability_max_abs_logit_drift": float(
                args.repeatability_max_abs_logit_drift
            ),
            "frozen_config_json": (
                str(args.frozen_config_json.resolve())
                if args.frozen_config_json is not None
                else None
            ),
        },
        "paths": paths,
        "source_sha256": {
            "evaluator": _file_sha256(Path(__file__)),
            "closed_loop": _file_sha256(REPO_ROOT / "nav3r/navigation/r2r_closed_loop.py"),
            "correctnav_policy": _file_sha256(REPO_ROOT / "nav3r/navigation/correctnav_policy.py"),
            "fis_policy": _file_sha256(REPO_ROOT / "nav3r/navigation/correctnav_fis_policy.py"),
            "frozen_config": (
                _file_sha256(args.frozen_config_json)
                if args.frozen_config_json is not None
                else None
            ),
        },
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
    parser.add_argument("--group-label", default="")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--evaluation-seed",
        type=int,
        default=42,
        help="fixed environment/inference RNG seed shared by every paired group",
    )
    parser.add_argument("--correctnav-root", type=Path, required=True)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--vision-tower-path", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--habitat-config", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, default=None)
    parser.add_argument("--video-fps", type=int, default=4)
    parser.add_argument("--split", default="val_unseen")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--max-errors", type=int, default=3)
    parser.add_argument("--prediction-horizon", type=int, default=6)
    parser.add_argument("--max-history-frames", type=int, default=12)
    parser.add_argument("--max-reconstruction-frames", type=int, default=8)
    parser.add_argument("--max-steps", type=int, default=162)
    parser.add_argument("--success-distance", type=float, default=3.0)
    parser.add_argument("--safety-margin", type=float, default=0.20)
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
    parser.add_argument("--lora-path", type=Path)
    parser.add_argument("--fis-adapter-path", type=Path)
    parser.add_argument(
        "--fis-ablation",
        choices=("full", "depth_only", "point_only", "single_system", "zero_point"),
        default="full",
    )
    parser.add_argument("--vlnce-root", type=Path)
    parser.add_argument("--depth-checkpoint", type=Path)
    parser.add_argument("--depth-checkpoint-sha256", default="")
    parser.add_argument("--sonata-checkpoint", type=Path)
    parser.add_argument("--sonata-checkpoint-sha256", default="")
    parser.add_argument("--point-worker-python", type=Path)
    parser.add_argument("--point-worker-root", type=Path)
    parser.add_argument("--sonata-root", type=Path)
    parser.add_argument("--zplusm-weights-sha256", default="")
    parser.add_argument("--slow-interval", type=int, default=4)
    parser.add_argument("--confidence-threshold", type=float, default=0.45)
    parser.add_argument("--max-point-age", type=int, default=8)
    parser.add_argument("--memory-tokens", type=int, default=16)
    parser.add_argument(
        "--repeatability-max-abs-logit-drift", type=float, default=1.0e-5
    )
    parser.add_argument("--frozen-config-json", type=Path)
    parser.add_argument("--formal", action="store_true")
    args = parser.parse_args()
    if (
        args.repeatability_max_abs_logit_drift < 0
        or not math.isfinite(args.repeatability_max_abs_logit_drift)
    ):
        parser.error("repeatability max-abs logit drift must be finite and nonnegative")
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error("invalid evaluation shard configuration")
    if args.policy_mode in {"single1_zplusm", "fis_single1_zplusm"}:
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
    if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}:
        required = (
            args.lora_path,
            args.fis_adapter_path,
            args.vlnce_root,
            args.depth_checkpoint,
            args.sonata_checkpoint,
            args.zplusm_weights,
            args.point_worker_python,
            args.point_worker_root,
            args.sonata_root,
        )
        if any(value is None for value in required):
            parser.error("FIS modes require LoRA/adapter/VLN-CE/depth/zplusm/Sonata paths")
        if not all(
            (
                args.depth_checkpoint_sha256,
                args.zplusm_weights_sha256,
                args.sonata_checkpoint_sha256,
            )
        ):
            parser.error("FIS modes require frozen checkpoint SHA256 values")
    elif args.fis_ablation != "full":
        parser.error("FIS ablations require a FIS policy mode")
    if args.formal:
        if args.split != "val_unseen":
            parser.error("--formal is reserved for the frozen val_unseen run")
        if args.max_episodes != 0:
            parser.error("formal val_unseen must cover the complete shard")
        if args.video_root is None:
            parser.error("formal val_unseen requires --video-root")
        if args.frozen_config_json is None:
            parser.error("formal val_unseen requires --frozen-config-json")
        if args.fis_ablation != "full":
            parser.error("formal G0/G1/G2/G3 does not permit supplemental FIS ablations")
    elif args.split == "val_unseen":
        parser.error("val_unseen is blocked until --formal and a frozen config are supplied")
    return args


def main() -> None:
    args = _parse_args()
    paths = _validate_paths(args)
    args._evaluation_attestation = _evaluation_attestation(args)
    if args.validate_only:
        print(
            json.dumps(
                {
                    "status": "valid",
                    "paths": paths,
                    "evaluation_attestation": args._evaluation_attestation,
                },
                indent=2,
            )
        )
        return

    if args.no_resume and args.output_jsonl.exists():
        raise FileExistsError(
            f"Refusing to overwrite existing output: {args.output_jsonl}"
        )
    existing = [] if args.no_resume else _existing_records(args.output_jsonl)
    for record in existing:
        if record.get("status") != "complete":
            continue
        recorded_model_seed = record.get("model_seed", record.get("evaluation_seed"))
        if int(recorded_model_seed if recorded_model_seed is not None else -1) != int(args.seed):
            raise RuntimeError(
                "resume output model seed differs from the requested checkpoint seed"
            )
        if int(record.get("evaluation_seed", -1)) != int(args.evaluation_seed):
            raise RuntimeError(
                "resume output evaluation seed differs from the fixed paired seed"
            )
        if str(record.get("fis_ablation", "full")) != args.fis_ablation:
            raise RuntimeError("resume output FIS ablation differs from the requested run")
        if record.get("evaluation_attestation") != args._evaluation_attestation:
            raise RuntimeError(
                "resume output was produced under a different code/checkpoint/protocol attestation"
            )
        if int(record.get("evaluation_shard_index", -1)) != int(args.shard_index):
            raise RuntimeError("resume output evaluation shard index differs")
        if int(record.get("evaluation_num_shards", -1)) != int(args.num_shards):
            raise RuntimeError("resume output evaluation shard count differs")
    if args.formal:
        attestation = args._formal_attestation
        for record in existing:
            recorded = record.get("formal_attestation")
            if recorded != attestation:
                raise RuntimeError(
                    "formal resume output was produced under a different frozen configuration"
                )
    completed_ids = _validated_resume_identities(existing)
    for record in existing:
        if args.video_root is not None:
            recorded_video = record.get("video_path")
            valid_video = bool(
                recorded_video
                and Path(recorded_video).is_file()
                and Path(recorded_video).stat().st_size > 0
            )
            if args.formal and not valid_video:
                raise RuntimeError(
                    "formal resume found a completed episode with missing/empty MP4; "
                    "rerunning that episode would violate the one-shot panel"
                )
            if not valid_video:
                raise RuntimeError(
                    "resume found a completed episode with missing/empty video; "
                    "retain the evidence and start a clean trial"
                )
    error_count = 0

    import random
    import numpy as np

    random.seed(args.evaluation_seed)
    np.random.seed(args.evaluation_seed)
    try:
        import torch

        torch.manual_seed(args.evaluation_seed)
        torch.cuda.manual_seed_all(args.evaluation_seed)
    except ImportError:
        pass

    env = _build_habitat_env(args)
    target_episodes = _evaluation_episode_target(env, args.max_episodes)
    if len(completed_ids) > target_episodes:
        raise RuntimeError(
            "resume output contains more unique completed identities than the "
            f"post-sharding target: {len(completed_ids)}/{target_episodes}"
        )

    if args.policy_mode in {"fis_single1", "fis_single1_zplusm"}:
        semantic_policy = CorrectNavFISPolicy(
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
            device_map=args.device_map,
            slow_interval=args.slow_interval,
            confidence_threshold=args.confidence_threshold,
            max_point_age=args.max_point_age,
            max_steps=args.max_steps,
            memory_tokens=args.memory_tokens,
            prediction_horizon=args.prediction_horizon,
            sensor_size=args.sensor_size,
            point_worker_python=args.point_worker_python,
            point_worker_root=args.point_worker_root,
            repo_root=REPO_ROOT,
            sonata_root=args.sonata_root,
            ablation_mode=args.fis_ablation,
        )
    else:
        semantic_policy = CorrectNavPolicy(
            correctnav_root=args.correctnav_root,
            model_path=args.model_path,
            vision_tower_path=args.vision_tower_path,
            device_map=args.device_map,
            max_new_tokens=args.max_new_tokens,
            prompt_profile=(
                "correctnav_eval_vln_r2r_6"
                if args.policy_mode == "official4"
                else "paired_fis"
            ),
        )
    geometry_provider = None
    if args.policy_mode in {"single1_zplusm", "fis_single1_zplusm"}:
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
        safety_margin_m=args.safety_margin,
    )
    summary_path = args.output_jsonl.with_suffix(".summary.json")

    try:
        for _ in range(target_episodes):
            observation = env.reset()
            episode_id = _episode_id(env, observation)
            episode_metadata = _episode_metadata(env, observation)
            current_resume_identity = _resume_identity(
                {"episode_id": episode_id, **episode_metadata}
            )
            if current_resume_identity in completed_ids:
                continue
            try:
                video_path = None
                if args.video_root is not None:
                    safe_episode_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", episode_id)
                    video_group = args.group_label or args.policy_mode
                    video_path = args.video_root / video_group / f"episode_{safe_episode_id}.mp4"
                record = run_r2r_episode(
                    env=env,
                    initial_observation=observation,
                    semantic_policy=semantic_policy,
                    settings=settings,
                    geometry_provider=geometry_provider,
                    episode_id=episode_id,
                    sample_identity=current_resume_identity,
                    goal_positions=episode_metadata.get("goal_positions", []),
                    reference_path=episode_metadata.get("reference_path"),
                    video_path=video_path,
                    video_fps=args.video_fps,
                    repeatability_probe=(
                        getattr(
                            semantic_policy,
                            "inference_repeatability_audit",
                            None,
                        )
                        is None
                    ),
                    repeatability_max_abs_logit_drift=(
                        args.repeatability_max_abs_logit_drift
                    ),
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
            record.update(episode_metadata)
            record["paired_identity_sha256"] = current_resume_identity
            record["model_seed"] = int(args.seed)
            record["evaluation_seed"] = int(args.evaluation_seed)
            record["evaluation_shard_index"] = int(args.shard_index)
            record["evaluation_num_shards"] = int(args.num_shards)
            record["group_label"] = args.group_label or args.policy_mode
            record["fis_ablation"] = args.fis_ablation
            record["evaluation_attestation"] = args._evaluation_attestation
            if args.formal:
                record["formal_attestation"] = args._formal_attestation
            if (
                record.get("status") == "complete"
            ):
                _register_completed_identity(
                    completed_ids, current_resume_identity
                )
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
        _validate_evaluation_coverage(
            completed_ids=completed_ids,
            record_count=len(existing),
            target_episodes=target_episodes,
            error_count=error_count,
        )
    finally:
        close_policy = getattr(semantic_policy, "close", None)
        if callable(close_policy):
            close_policy()
        env.close()


if __name__ == "__main__":
    main()
