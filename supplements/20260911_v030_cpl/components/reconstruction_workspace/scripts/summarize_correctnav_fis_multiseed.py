#!/usr/bin/env python3
"""Strict full-episode, three-seed G0/G1/G2/G3 R2R-CE summary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from nav3r.navigation.r2r_closed_loop import (
    VLNCE_FASTDTW_RADIUS,
    VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
    VLNCE_FASTDTW_VERSION,
    VLNCE_NDTW_BACKEND,
    vlnce_ndtw_sdtw,
)

SEEDS = (42, 123, 777)
METRICS = (
    "sr",
    "spl",
    "ne",
    "os",
    "ndtw",
    "sdtw",
    "mean_collisions",
    "collision_episode_rate",
    "collision_per_step_rate",
    "mean_steps",
    "action_override_rate",
    "slow_refresh_ratio",
    "mean_policy_inference_seconds",
    "mean_end_to_end_step_seconds",
    "mean_point_refresh_seconds",
    "invalid_action_rate",
    "episode_throughput_per_second",
    "max_main_cuda_memory_allocated_mib",
    "max_point_cuda_memory_allocated_mib",
)


def fixed_protocol_profile(policy_mode: str) -> dict[str, Any]:
    official = policy_mode == "official4"
    fis = policy_mode.startswith("fis_")
    if policy_mode not in {
        "official4", "single1", "single1_zplusm",
        "fis_single1", "fis_single1_zplusm",
    }:
        raise ValueError(f"unknown CorrectNav/FIS policy mode: {policy_mode}")
    return {
        "prediction_horizon": 6 if official else 4,
        "execution_chunk": 4 if official else 1,
        "max_history_frames": 12 if official else 8,
        "history_sampling_profile": (
            "correctnav_eval_vln_r2r_6_np_linspace_dtype_int"
            if official else "rolling_recent"
        ),
        "max_reconstruction_frames": 8,
        "max_steps": 162,
        "success_distance_m": 3.0,
        "sensor_size": 1024 if official else 384,
        "rgb_hfov_deg": 120.0,
        "memory_tokens": 16,
        "max_new_tokens": 4096 if official else 128,
        "prompt_profile": (
            "correctnav_eval_vln_r2r_6" if official else "paired_fis"
        ),
        "rgb_preprocess_profile": (
            "correctnav_eval_vln_r2r_6_bgr2rgb_cv2_384"
            if official else "habitat_rgb_native"
        ),
        "semantic_pixel_dtype": (
            "torch.float16" if official else "torch.bfloat16"
        ),
        "generation_cuda_autocast": official,
        "action_decoder": (
            "fis_fast_action_head" if fis
            else "correctnav_autoregressive_text"
        ),
        "action_parser_profile": (
            "fis_fast_action_head_argmax" if fis
            else "correctnav_eval_vln_r2r_6_first_four_csv_fields"
            if official
            else "nav3r_global_regex_limit_prediction_horizon"
        ),
        "effective_max_new_tokens": None if fis else (4096 if official else 128),
        "attention_implementation": "sdpa",
        "official_reference_attention_implementation": (
            "flash_attention_2" if official else None
        ),
        "attention_backend_deviation_reason": (
            "flash_attn_not_installed_in_fixed_remote_environment"
            if official else None
        ),
        "repeatability_max_abs_logit_drift": 1.0e-5,
        "ndtw_reference_source": "r2r_v1_3_episode_reference_path",
        "ndtw_trajectory_sampling": "habitat_agent_position_initial_and_changed_steps",
        "ndtw_distance": "euclidean_l2",
        "ndtw_backend": VLNCE_NDTW_BACKEND,
        "ndtw_fastdtw_version": VLNCE_FASTDTW_VERSION,
        "ndtw_fastdtw_radius": VLNCE_FASTDTW_RADIUS,
        "ndtw_fastdtw_source_archive_sha256": (
            VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
        ),
        "ndtw_success_distance_m": 3.0,
    }


def canonical_identity(record: Mapping[str, Any]) -> str:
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


def validate_record_dtw_metrics(
    record: Mapping[str, Any], *, label: str, identity: str
) -> dict[str, Any]:
    audit = record.get("dtw_audit")
    if not isinstance(audit, Mapping):
        raise RuntimeError(f"{label} has no DTW audit: {identity}")
    expected_protocol = {
        "backend": VLNCE_NDTW_BACKEND,
        "fastdtw_version": VLNCE_FASTDTW_VERSION,
        "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
        "fastdtw_source_archive_sha256": VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
        "reference_source": "r2r_v1_3_episode_reference_path",
        "success_distance_m": 3.0,
    }
    mismatch = {
        key: {"expected": value, "recorded": audit.get(key)}
        for key, value in expected_protocol.items()
        if audit.get(key) != value
    }
    reference_path = record.get("reference_path")
    trajectory = audit.get("trajectory_positions")
    if not isinstance(reference_path, list) or not reference_path:
        mismatch["reference_path"] = {"expected": "nonempty", "recorded": reference_path}
    if not isinstance(trajectory, list) or not trajectory:
        mismatch["trajectory_positions"] = {"expected": "nonempty", "recorded": trajectory}
    if mismatch:
        raise RuntimeError(f"{label} DTW protocol mismatch for {identity}: {mismatch}")
    recomputed = vlnce_ndtw_sdtw(
        trajectory,
        reference_path,
        success_distance_m=3.0,
        success=float(record["success"]),
    )
    numeric_fields = ("dtw_distance", "ndtw", "sdtw")
    recorded_values = {
        "dtw_distance": audit.get("dtw_distance"),
        "ndtw": record.get("ndtw"),
        "sdtw": record.get("sdtw"),
    }
    drift = {
        field: {
            "expected": float(recomputed[field]),
            "recorded": recorded_values[field],
        }
        for field in numeric_fields
        if recorded_values[field] is None
        or not np.isclose(
            float(recorded_values[field]),
            float(recomputed[field]),
            rtol=1.0e-12,
            atol=1.0e-12,
        )
    }
    expected_counts = {
        "trajectory_position_count": len(trajectory),
        "reference_position_count": len(reference_path),
    }
    drift.update(
        {
            key: {"expected": value, "recorded": audit.get(key)}
            for key, value in expected_counts.items()
            if audit.get(key) != value
        }
    )
    if drift:
        raise RuntimeError(f"{label} DTW recomputation mismatch for {identity}: {drift}")
    return {
        "status": "passed",
        **expected_protocol,
        **expected_counts,
    }


def load_records(
    paths: Iterable[Path], *, require_video: bool
) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    errors: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("status") == "error":
                    errors.append(record)
                    continue
                if record.get("status") != "complete":
                    continue
                identity = canonical_identity(record)
                recorded_identity = record.get("paired_identity_sha256")
                if recorded_identity is not None and recorded_identity != identity:
                    raise RuntimeError(
                        f"paired identity digest mismatch in {path}:{line_number}"
                    )
                if identity in records:
                    raise RuntimeError(
                        f"duplicate paired identity in {path}:{line_number}: {identity}"
                    )
                if require_video:
                    video = Path(str(record.get("video_path") or ""))
                    if not video.is_file() or video.stat().st_size <= 0:
                        raise RuntimeError(
                            f"missing/empty formal video for {identity}: {video}"
                        )
                if require_video:
                    attestation = record.get("evaluation_attestation")
                    if not isinstance(attestation, Mapping):
                        raise RuntimeError(
                            f"formal record has no evaluation attestation: {identity}"
                        )
                    payload = attestation.get("payload")
                    if attestation.get("sha256") != hashlib.sha256(
                        json.dumps(
                            payload,
                            ensure_ascii=False,
                            sort_keys=True,
                            separators=(",", ":"),
                        ).encode("utf-8")
                    ).hexdigest():
                        raise RuntimeError(
                            f"formal evaluation attestation digest mismatch: {identity}"
                        )
                records[identity] = record
    if errors:
        first = errors[0]
        raise RuntimeError(
            f"formal group contains {len(errors)} episode errors; first={first.get('episode_id')} "
            f"{first.get('error_type')}: {first.get('error')}"
        )
    if not records:
        raise RuntimeError("formal group contains no complete episode records")
    return records


def validate_formal_attestation(
    records: Mapping[str, Mapping[str, Any]],
    *,
    group_label: str,
    seed: int,
    evaluation_seed: int,
    policy_mode: str,
    frozen_config_sha256: str,
) -> None:
    expected = {
        "group_label": group_label,
        "seed": int(seed),
        "evaluation_seed": int(evaluation_seed),
        "policy_mode": policy_mode,
        "frozen_config_sha256": frozen_config_sha256,
    }
    for identity, record in records.items():
        attestation = record.get("formal_attestation")
        if not isinstance(attestation, Mapping):
            raise RuntimeError(f"formal record has no attestation: {identity}")
        mismatch = {
            key: {"expected": value, "recorded": attestation.get(key)}
            for key, value in expected.items()
            if attestation.get(key) != value
        }
        if mismatch:
            raise RuntimeError(
                f"formal attestation mismatch for {identity}: {mismatch}"
            )


def validate_evaluation_seed(
    records: Mapping[str, Mapping[str, Any]], *, expected: int, label: str
) -> None:
    mismatches = [
        identity
        for identity, record in records.items()
        if int(record.get("evaluation_seed", -1)) != int(expected)
    ]
    if mismatches:
        raise RuntimeError(
            f"{label} does not use the fixed paired evaluation seed {expected}; "
            f"first={mismatches[0]}"
        )


def validate_evaluation_attestation(
    records: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    split: str,
    policy_mode: str,
    group_label: str,
    model_seed: int,
    evaluation_seed: int,
    fis_ablation: str,
    num_shards: int,
    require_complete_shard_coverage: bool = True,
) -> dict[str, Any]:
    protocol_profile_keys = (
        "prediction_horizon",
        "execution_chunk",
        "max_history_frames",
        "history_sampling_profile",
        "max_reconstruction_frames",
        "max_steps",
        "success_distance_m",
        "safety_margin_m",
        "sensor_size",
        "rgb_hfov_deg",
        "slow_interval",
        "confidence_threshold",
        "max_point_age",
        "memory_tokens",
        "max_new_tokens",
        "prompt_profile",
        "rgb_preprocess_profile",
        "semantic_pixel_dtype",
        "generation_cuda_autocast",
        "action_decoder",
        "action_parser_profile",
        "effective_max_new_tokens",
        "attention_implementation",
        "official_reference_attention_implementation",
        "attention_backend_deviation_reason",
        "repeatability_max_abs_logit_drift",
        "ndtw_reference_source",
        "ndtw_trajectory_sampling",
        "ndtw_distance",
        "ndtw_backend",
        "ndtw_fastdtw_version",
        "ndtw_fastdtw_radius",
        "ndtw_fastdtw_source_archive_sha256",
        "ndtw_success_distance_m",
    )
    expected_payload = {
        "split": split,
        "policy_mode": policy_mode,
        "group_label": group_label,
        "model_seed": int(model_seed),
        "evaluation_seed": int(evaluation_seed),
        "fis_ablation": fis_ablation,
        "num_shards": int(num_shards),
    }
    expected_fixed_protocol = fixed_protocol_profile(policy_mode)
    attestation_sha256: set[str] = set()
    observed_shards: set[int] = set()
    dtw_audits: list[dict[str, Any]] = []
    for identity, record in records.items():
        dtw_audits.append(
            validate_record_dtw_metrics(record, label=label, identity=identity)
        )
        attestation = record.get("evaluation_attestation")
        payload = (
            attestation.get("payload")
            if isinstance(attestation, Mapping)
            else None
        )
        if not isinstance(payload, Mapping):
            raise RuntimeError(f"{label} has no evaluation attestation: {identity}")
        digest = hashlib.sha256(
            json.dumps(
                payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        if attestation.get("sha256") != digest:
            raise RuntimeError(
                f"{label} evaluation attestation digest mismatch: {identity}"
            )
        mismatch = {
            key: {"expected": value, "recorded": payload.get(key)}
            for key, value in expected_payload.items()
            if payload.get(key) != value
        }
        mismatch.update(
            {
                f"payload.{key}": {
                    "expected": "present",
                    "recorded": payload.get(key),
                }
                for key in protocol_profile_keys
                if key not in payload
            }
        )
        mismatch.update(
            {
                f"payload.{key}": {
                    "expected": value,
                    "recorded": payload.get(key),
                }
                for key, value in expected_fixed_protocol.items()
                if payload.get(key) != value
            }
        )
        source_sha = payload.get("source_sha256", {})
        official_sha = (
            source_sha.get("correctnav_official_evaluator")
            if isinstance(source_sha, Mapping)
            else None
        )
        if not isinstance(official_sha, str) or len(official_sha) != 64:
            mismatch["payload.source_sha256.correctnav_official_evaluator"] = {
                "expected": "64-character SHA256",
                "recorded": official_sha,
            }
        expected_record = {
            "policy_mode": policy_mode,
            "group_label": group_label,
            "model_seed": int(model_seed),
            "evaluation_seed": int(evaluation_seed),
            "fis_ablation": fis_ablation,
            "evaluation_num_shards": int(num_shards),
        }
        mismatch.update(
            {
                f"record.{key}": {"expected": value, "recorded": record.get(key)}
                for key, value in expected_record.items()
                if record.get(key) != value
            }
        )
        shard = int(record.get("evaluation_shard_index", -1))
        if not 0 <= shard < num_shards:
            mismatch["record.evaluation_shard_index"] = {
                "expected": f"0..{num_shards - 1}",
                "recorded": shard,
            }
        if mismatch:
            raise RuntimeError(
                f"{label} evaluation protocol mismatch for {identity}: {mismatch}"
            )
        attestation_sha256.add(digest)
        observed_shards.add(shard)
    if len(attestation_sha256) != 1:
        raise RuntimeError(f"{label} contains mixed evaluation attestations")
    expected_shards = set(range(num_shards))
    if require_complete_shard_coverage and observed_shards != expected_shards:
        raise RuntimeError(
            f"{label} evaluation shard coverage mismatch: "
            f"{sorted(observed_shards)} != {sorted(expected_shards)}"
        )
    return {
        "status": "passed",
        **expected_payload,
        **{key: payload[key] for key in protocol_profile_keys},
        "episode_count": len(records),
        "observed_shards": sorted(observed_shards),
        "dtw_metric_recomputation": {
            "status": "passed",
            "episode_count": len(dtw_audits),
            "backend": VLNCE_NDTW_BACKEND,
            "fastdtw_version": VLNCE_FASTDTW_VERSION,
            "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
            "fastdtw_source_archive_sha256": (
                VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
            ),
            "reference_source": "r2r_v1_3_episode_reference_path",
            "success_distance_m": 3.0,
        },
        "evaluation_attestation_sha256": next(iter(attestation_sha256)),
    }


def validate_policy_runtime_profile(
    records: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    prompt_profile: str,
    pixel_values_dtype: str,
    generation_cuda_autocast: bool,
    action_decoder: str,
    action_parser_profile: str,
    effective_max_new_tokens: int | None,
    history_sampling_profile: str,
    max_history_frames: int,
    attention_implementation: str,
) -> dict[str, Any]:
    traces = _trace_values(records)
    if not traces:
        raise RuntimeError(f"{label} has no trace for the policy runtime profile")
    expected_runtime = {
        "prompt_profile": prompt_profile,
        "pixel_values_dtype": pixel_values_dtype,
        "generation_cuda_autocast": generation_cuda_autocast,
        "action_decoder": action_decoder,
        "action_parser_profile": action_parser_profile,
        "effective_max_new_tokens": effective_max_new_tokens,
        "attention_implementation": attention_implementation,
    }
    expected = {
        **expected_runtime,
        "history_sampling_profile": history_sampling_profile,
        "max_history_frames": int(max_history_frames),
    }
    for index, step in enumerate(traces):
        runtime = step.get("policy_runtime")
        if not isinstance(runtime, Mapping):
            raise RuntimeError(f"{label} trace {index} has no policy runtime")
        mismatch = {
            key: {"expected": value, "recorded": runtime.get(key)}
            for key, value in expected_runtime.items()
            if runtime.get(key) != value
        }
        if step.get("policy_history_sampling_profile") != history_sampling_profile:
            mismatch["policy_history_sampling_profile"] = {
                "expected": history_sampling_profile,
                "recorded": step.get("policy_history_sampling_profile"),
            }
        history_length = int(step.get("policy_observation_history_length", -1))
        indices = step.get("policy_history_indices")
        frame_count = int(step.get("policy_input_frame_count", -1))
        if history_length < 1 or not isinstance(indices, list):
            mismatch["policy_history_indices"] = {
                "expected": "nonempty causal history",
                "recorded": indices,
            }
        else:
            limit = min(history_length, int(max_history_frames))
            if history_sampling_profile == "rolling_recent":
                expected_indices = list(range(history_length - limit, history_length))
            elif history_sampling_profile == (
                "correctnav_eval_vln_r2r_6_np_linspace_dtype_int"
            ):
                expected_indices = np.linspace(
                    0, history_length - 1, limit, dtype=np.int64
                ).tolist()
            else:
                raise ValueError(
                    f"unsupported history sampling profile: {history_sampling_profile}"
                )
            if indices != expected_indices or frame_count != len(expected_indices):
                mismatch["policy_history_indices"] = {
                    "expected": expected_indices,
                    "recorded": indices,
                    "input_frame_count": frame_count,
                }
        if mismatch:
            raise RuntimeError(
                f"{label} policy runtime profile mismatch at trace {index}: {mismatch}"
            )
    return {"status": "passed", "trace_count": len(traces), **expected}


def validate_rgb_runtime_alignment(
    records: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    audit_key: str,
) -> dict[str, Any]:
    traces = _trace_values(records)
    if not traces:
        raise RuntimeError(f"{label} has no trace for the RGB runtime audit")
    for index, step in enumerate(traces):
        runtime = step.get("policy_runtime")
        parameter_audit = (
            runtime.get("parameter_audit", {})
            if isinstance(runtime, Mapping)
            else {}
        )
        audit = parameter_audit.get(audit_key, {})
        if (
            audit.get("status") != "passed"
            or audit.get("vision_dtype") != "torch.bfloat16"
            or audit.get("input_dtype") != audit.get("vision_dtype")
            or audit.get("input_device") != audit.get("vision_device")
            or audit.get("device_matches_rgb_projector") is not True
            or audit.get("dtype_matches_rgb_projector") is not True
            or audit.get("rgb_projector_device_is_uniform") is not True
            or audit.get("rgb_projector_dtype_is_uniform") is not True
            or audit.get("vision_parameters_frozen") is not True
            or audit.get("vision_tower_eval_mode") is not True
            or int(audit.get("vision_parameter_count", 0)) <= 0
        ):
            raise RuntimeError(
                f"{label} vision/projector runtime audit failed at trace {index}"
            )
    return {
        "status": "passed",
        "trace_count": len(traces),
        "audit_key": audit_key,
        "vision_dtype": "torch.bfloat16",
        "input_dtype": "torch.bfloat16",
    }


def validate_fis_runtime_alignment(
    records: Mapping[str, Mapping[str, Any]], *, label: str
) -> dict[str, Any]:
    return validate_rgb_runtime_alignment(
        records,
        label=label,
        audit_key="fis_vision_projector_runtime_alignment",
    )


def validate_inference_repeatability(
    records: Mapping[str, Mapping[str, Any]],
    *,
    label: str,
    expected_tolerance: float,
    require_logits: bool,
) -> dict[str, Any]:
    maximum = 0.0
    for identity, record in records.items():
        audit = record.get("inference_repeatability_audit", {})
        drift = float(audit.get("max_abs_logit_drift", float("inf")))
        if (
            audit.get("schema") != "nav3r-correctnav-inference-repeatability/v1"
            or audit.get("status") != "passed"
            or audit.get("same_input_repeated_without_environment_step") is not True
            or float(audit.get("max_abs_logit_drift_tolerance", -1.0))
            != float(expected_tolerance)
            or drift > float(expected_tolerance)
            or audit.get("actions_exact") is not True
            or audit.get("text_exact") is not True
            or audit.get("logits_shape_equal") is not True
            or audit.get("logits_finite") is not True
            or audit.get("slow_subgoal_categories_exact") is not True
            or audit.get("excluded_from_navigation_efficiency_metrics") is not True
            or float(audit.get("probe_extra_seconds", -1.0)) < 0.0
            or (require_logits and audit.get("logits_compared") is not True)
        ):
            raise RuntimeError(
                f"{label} same-input inference repeatability failed: {identity}"
            )
        maximum = max(maximum, drift)
    return {
        "status": "passed",
        "episode_count": len(records),
        "max_abs_logit_drift_tolerance": float(expected_tolerance),
        "maximum_observed_abs_logit_drift": maximum,
        "logits_required": bool(require_logits),
    }


def _trace_values(records: Mapping[str, Mapping[str, Any]]) -> list[Mapping[str, Any]]:
    return [step for record in records.values() for step in record.get("trace", [])]


def metrics(records: Mapping[str, Mapping[str, Any]]) -> dict[str, float | None]:
    values = list(records.values())
    required_metric_fields = (
        "success", "spl", "distance_to_goal", "oracle_success", "ndtw", "sdtw"
    )
    for identity, item in records.items():
        for field in required_metric_fields:
            if field not in item or not np.isfinite(float(item[field])):
                raise RuntimeError(
                    f"episode {identity} omits finite required metric {field}"
                )
    traces = _trace_values(records)
    total_steps = sum(int(item.get("steps", 0)) for item in values)
    total_overrides = sum(int(item.get("overrides", 0)) for item in values)
    policy_latency = [
        float(step["policy_runtime"]["inference_seconds"])
        for step in traces
        if isinstance(step.get("policy_runtime"), Mapping)
        and step["policy_runtime"].get("inference_seconds") is not None
    ]
    point_latency = [
        float(step["point_runtime"]["seconds"])
        for step in traces
        if isinstance(step.get("point_runtime"), Mapping)
        and step["point_runtime"].get("status") == "complete"
        and step["point_runtime"].get("seconds") is not None
    ]
    end_to_end_latency = [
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
    collisions = [float(item.get("collision_count", 0)) for item in values]
    return {
        "sr": float(np.mean([float(item["success"]) for item in values])),
        "spl": float(np.mean([float(item["spl"]) for item in values])),
        "ne": float(np.mean([float(item["distance_to_goal"]) for item in values])),
        "os": float(np.mean([float(item["oracle_success"]) for item in values])),
        "ndtw": float(np.mean([float(item["ndtw"]) for item in values])),
        "sdtw": float(np.mean([float(item["sdtw"]) for item in values])),
        "mean_collisions": float(np.mean(collisions)),
        "collision_episode_rate": float(np.mean([value > 0 for value in collisions])),
        "collision_per_step_rate": float(sum(collisions) / max(total_steps, 1)),
        "mean_steps": float(np.mean([int(item.get("steps", 0)) for item in values])),
        "action_override_rate": float(total_overrides / max(total_steps, 1)),
        "slow_refresh_ratio": float(
            sum(int(bool(step.get("slow_refresh", False))) for step in traces)
            / max(len(traces), 1)
        ),
        "mean_policy_inference_seconds": (
            float(np.mean(policy_latency)) if policy_latency else None
        ),
        "mean_end_to_end_step_seconds": (
            float(np.mean(end_to_end_latency)) if end_to_end_latency else None
        ),
        "mean_point_refresh_seconds": (
            float(np.mean(point_latency)) if point_latency else None
        ),
        "invalid_action_rate": 0.0,
        "episode_throughput_per_second": float(
            len(values)
            / max(sum(float(item.get("duration_seconds", 0.0)) for item in values), 1e-9)
        ),
        "max_main_cuda_memory_allocated_mib": max(main_memory) if main_memory else None,
        "max_point_cuda_memory_allocated_mib": max(point_memory) if point_memory else None,
    }


def subtract(
    left: Mapping[str, float | None], right: Mapping[str, float | None]
) -> dict[str, float | None]:
    return {
        name: (
            None
            if left.get(name) is None or right.get(name) is None
            else float(left[name] - right[name])
        )
        for name in METRICS
    }


def action_diff(
    left: Mapping[str, Mapping[str, Any]],
    right: Mapping[str, Mapping[str, Any]],
    *,
    left_field: str = "raw_action",
    right_field: str = "raw_action",
) -> dict[str, Any]:
    differing = compared = length_difference = 0
    episode_differences = 0
    for identity in sorted(left):
        a = [str(step.get(left_field)) for step in left[identity].get("trace", [])]
        b = [str(step.get(right_field)) for step in right[identity].get("trace", [])]
        common = min(len(a), len(b))
        local = sum(a[index] != b[index] for index in range(common))
        local_length = abs(len(a) - len(b))
        differing += local
        compared += common
        length_difference += local_length
        episode_differences += int(local > 0 or local_length > 0)
    return {
        "paired_episodes_with_any_raw_action_difference": episode_differences,
        "paired_episode_difference_rate": float(episode_differences / len(left)),
        "aligned_steps_compared": compared,
        "aligned_raw_action_differences": differing,
        "aligned_raw_action_difference_rate": float(differing / max(compared, 1)),
        "total_trace_length_difference": length_difference,
        "left_action_field": left_field,
        "right_action_field": right_field,
    }


def paired_episode_action_diff(
    left: Mapping[str, Mapping[str, Any]],
    right: Mapping[str, Mapping[str, Any]],
    *,
    left_field: str = "raw_action",
    right_field: str = "raw_action",
) -> list[dict[str, Any]]:
    """Return compact per-episode evidence behind an aggregate action diff."""

    rows: list[dict[str, Any]] = []
    for identity in sorted(left):
        left_record = left[identity]
        right_record = right[identity]
        a = [str(step.get(left_field)) for step in left_record.get("trace", [])]
        b = [str(step.get(right_field)) for step in right_record.get("trace", [])]
        common = min(len(a), len(b))
        pair_counts: dict[str, int] = {}
        differing = 0
        for index in range(common):
            if a[index] == b[index]:
                continue
            differing += 1
            key = f"{a[index]} -> {b[index]}"
            pair_counts[key] = pair_counts.get(key, 0) + 1
        length_difference = abs(len(a) - len(b))
        rows.append(
            {
                "paired_identity_sha256": identity,
                "episode_id": str(left_record.get("episode_id", "")),
                "scene_id": str(left_record.get("scene_id", "")),
                "aligned_steps_compared": common,
                "aligned_action_differences": differing,
                "aligned_action_difference_rate": float(
                    differing / max(common, 1)
                ),
                "left_trace_length": len(a),
                "right_trace_length": len(b),
                "trace_length_difference": length_difference,
                "any_action_or_length_difference": bool(
                    differing or length_difference
                ),
                "differing_action_pair_counts": dict(sorted(pair_counts.items())),
                "left_action_field": left_field,
                "right_action_field": right_field,
            }
        )
    return rows


def canonical_json_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def failure_samples(
    records: Mapping[str, Mapping[str, Any]], limit: int = 20
) -> list[dict[str, Any]]:
    failed = [record for record in records.values() if float(record["success"]) < 0.5]
    failed.sort(
        key=lambda item: (
            -float(item.get("distance_to_goal", 0.0)),
            -int(item.get("collision_count", 0)),
            str(item.get("episode_id", "")),
        )
    )
    return [
        {
            "episode_id": str(item["episode_id"]),
            "scene_id": str(item.get("scene_id", "")),
            "instruction": str(item.get("instruction", "")),
            "ne": float(item["distance_to_goal"]),
            "os": float(item["oracle_success"]),
            "spl": float(item["spl"]),
            "ndtw": float(item.get("ndtw", 0.0)),
            "sdtw": float(item.get("sdtw", 0.0)),
            "steps": int(item.get("steps", 0)),
            "collisions": int(item.get("collision_count", 0)),
            "video_path": item.get("video_path"),
        }
        for item in failed[:limit]
    ]


def aggregate_seed_metrics(
    panels: Mapping[int, Mapping[str, Mapping[str, float | None]]]
) -> tuple[dict[str, dict[str, float | None]], dict[str, dict[str, float | None]]]:
    means: dict[str, dict[str, float | None]] = {}
    stds: dict[str, dict[str, float | None]] = {}
    for group in ("g0", "g1", "g2", "g3"):
        means[group] = {}
        stds[group] = {}
        for name in METRICS:
            values = [panels[seed][group][name] for seed in SEEDS]
            if any(value is None for value in values):
                means[group][name] = None
                stds[group][name] = None
            else:
                array = np.asarray(values, dtype=np.float64)
                means[group][name] = float(array.mean())
                stds[group][name] = float(array.std(ddof=1))
    return means, stds


def confidence_intervals_95(
    means: Mapping[str, Mapping[str, float | None]],
    stds: Mapping[str, Mapping[str, float | None]],
) -> dict[str, dict[str, dict[str, float] | None]]:
    # Student-t two-sided 95% critical value for three seeds (df=2).
    critical = 4.302652729911275
    result: dict[str, dict[str, dict[str, float] | None]] = {}
    for group in ("g0", "g1", "g2", "g3"):
        result[group] = {}
        for name in METRICS:
            mean = means[group][name]
            std = stds[group][name]
            if mean is None or std is None:
                result[group][name] = None
            else:
                half = critical * float(std) / np.sqrt(3.0)
                result[group][name] = {
                    "low": float(mean - half),
                    "high": float(mean + half),
                    "method": "Student-t, df=2, arithmetic mean across seeds",
                }
    return result


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--g0", type=Path, nargs="+", required=True)
    parser.add_argument("--g1", type=Path, nargs="+", required=True)
    for seed in SEEDS:
        parser.add_argument(f"--seed{seed}-g2", type=Path, nargs="+", required=True)
        parser.add_argument(f"--seed{seed}-g3", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-episodes", type=int, default=1839)
    parser.add_argument("--require-video", action="store_true")
    parser.add_argument("--frozen-config", type=Path)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.require_video and args.frozen_config is None:
        raise RuntimeError("formal video summary requires --frozen-config")
    frozen_payload = (
        json.loads(args.frozen_config.read_text(encoding="utf-8"))
        if args.frozen_config is not None
        else None
    )
    frozen_config_sha256 = (
        hashlib.sha256(args.frozen_config.read_bytes()).hexdigest()
        if args.frozen_config is not None
        else None
    )
    evaluation_seed = (
        int(frozen_payload["settings"]["evaluation_seed"])
        if frozen_payload is not None
        else 42
    )
    repeatability_tolerance = (
        float(frozen_payload["settings"]["repeatability_max_abs_logit_drift"])
        if frozen_payload is not None
        else 1.0e-5
    )
    common = {
        "g0": load_records(args.g0, require_video=args.require_video),
        "g1": load_records(args.g1, require_video=args.require_video),
    }
    seed_records: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    reference = set(common["g0"])
    if len(reference) != args.expected_episodes:
        raise RuntimeError(
            f"G0 episode count {len(reference)} != expected {args.expected_episodes}"
        )
    if set(common["g1"]) != reference:
        raise RuntimeError("G0/G1 episode identities are not strictly paired")
    if frozen_payload is not None:
        validate_evaluation_seed(common["g0"], expected=evaluation_seed, label="G0")
        validate_evaluation_seed(common["g1"], expected=evaluation_seed, label="G1")
    if frozen_config_sha256 is not None:
        protocol_evidence = {
            "g0": validate_evaluation_attestation(
                common["g0"], label="G0", split="val_unseen",
                policy_mode="single1", group_label="G0", model_seed=42,
                evaluation_seed=evaluation_seed, fis_ablation="full", num_shards=6,
            ),
            "g1": validate_evaluation_attestation(
                common["g1"], label="G1", split="val_unseen",
                policy_mode="single1_zplusm", group_label="G1", model_seed=42,
                evaluation_seed=evaluation_seed, fis_ablation="full", num_shards=6,
            ),
        }
        fis_alignment_evidence: dict[str, Any] = {}
        runtime_profile_evidence = {
            "g0": validate_policy_runtime_profile(
                common["g0"], label="G0", prompt_profile="paired_fis",
                pixel_values_dtype="torch.bfloat16",
                generation_cuda_autocast=False,
                action_decoder="correctnav_autoregressive_text",
                action_parser_profile=(
                    "nav3r_global_regex_limit_prediction_horizon"
                ),
                effective_max_new_tokens=128,
                history_sampling_profile="rolling_recent",
                max_history_frames=8,
                attention_implementation="sdpa",
            ),
            "g1": validate_policy_runtime_profile(
                common["g1"], label="G1", prompt_profile="paired_fis",
                pixel_values_dtype="torch.bfloat16",
                generation_cuda_autocast=False,
                action_decoder="correctnav_autoregressive_text",
                action_parser_profile=(
                    "nav3r_global_regex_limit_prediction_horizon"
                ),
                effective_max_new_tokens=128,
                history_sampling_profile="rolling_recent",
                max_history_frames=8,
                attention_implementation="sdpa",
            ),
        }
        rgb_alignment_evidence = {
            "g0": validate_rgb_runtime_alignment(
                common["g0"], label="G0",
                audit_key="correctnav_vision_projector_runtime_alignment",
            ),
            "g1": validate_rgb_runtime_alignment(
                common["g1"], label="G1",
                audit_key="correctnav_vision_projector_runtime_alignment",
            ),
        }
        repeatability_evidence = {
            "g0": validate_inference_repeatability(
                common["g0"], label="G0", expected_tolerance=repeatability_tolerance,
                require_logits=False,
            ),
            "g1": validate_inference_repeatability(
                common["g1"], label="G1", expected_tolerance=repeatability_tolerance,
                require_logits=False,
            ),
        }
        validate_formal_attestation(
            common["g0"], group_label="G0", seed=42,
            evaluation_seed=evaluation_seed,
            policy_mode="single1", frozen_config_sha256=frozen_config_sha256,
        )
        validate_formal_attestation(
            common["g1"], group_label="G1", seed=42,
            evaluation_seed=evaluation_seed,
            policy_mode="single1_zplusm", frozen_config_sha256=frozen_config_sha256,
        )
    for seed in SEEDS:
        groups = {
            "g0": common["g0"],
            "g1": common["g1"],
            "g2": load_records(
                getattr(args, f"seed{seed}_g2"), require_video=args.require_video
            ),
            "g3": load_records(
                getattr(args, f"seed{seed}_g3"), require_video=args.require_video
            ),
        }
        for name, records in groups.items():
            if set(records) != reference:
                raise RuntimeError(
                    f"seed{seed} {name} episode identities are not strictly paired"
                )
            if frozen_payload is not None:
                validate_evaluation_seed(
                    records,
                    expected=evaluation_seed,
                    label=f"seed{seed} {name}",
                )
        if frozen_config_sha256 is not None:
            for group in ("g2", "g3"):
                protocol_evidence[f"seed{seed}_{group}"] = (
                    validate_evaluation_attestation(
                        groups[group], label=f"seed{seed} {group.upper()}",
                        split="val_unseen",
                        policy_mode=(
                            "fis_single1" if group == "g2"
                            else "fis_single1_zplusm"
                        ),
                        group_label=group.upper(), model_seed=seed,
                        evaluation_seed=evaluation_seed, fis_ablation="full",
                        num_shards=6,
                    )
                )
                rgb_alignment_evidence[f"seed{seed}_{group}"] = (
                    validate_rgb_runtime_alignment(
                        groups[group], label=f"seed{seed} {group.upper()}",
                        audit_key="correctnav_vision_projector_runtime_alignment",
                    )
                )
                fis_alignment_evidence[f"seed{seed}_{group}"] = (
                    validate_fis_runtime_alignment(
                        groups[group], label=f"seed{seed} {group.upper()}"
                    )
                )
                runtime_profile_evidence[f"seed{seed}_{group}"] = (
                    validate_policy_runtime_profile(
                        groups[group], label=f"seed{seed} {group.upper()}",
                        prompt_profile="paired_fis",
                        pixel_values_dtype="torch.bfloat16",
                        generation_cuda_autocast=False,
                        action_decoder="fis_fast_action_head",
                        action_parser_profile="fis_fast_action_head_argmax",
                        effective_max_new_tokens=None,
                        history_sampling_profile="rolling_recent",
                        max_history_frames=8,
                        attention_implementation="sdpa",
                    )
                )
            repeatability_evidence[f"seed{seed}_g2"] = validate_inference_repeatability(
                groups["g2"], label=f"seed{seed} G2",
                expected_tolerance=repeatability_tolerance, require_logits=True,
            )
            repeatability_evidence[f"seed{seed}_g3"] = validate_inference_repeatability(
                groups["g3"], label=f"seed{seed} G3",
                expected_tolerance=repeatability_tolerance, require_logits=True,
            )
            validate_formal_attestation(
                groups["g2"], group_label="G2", seed=seed,
                evaluation_seed=evaluation_seed,
                policy_mode="fis_single1", frozen_config_sha256=frozen_config_sha256,
            )
            validate_formal_attestation(
                groups["g3"], group_label="G3", seed=seed,
                evaluation_seed=evaluation_seed,
                policy_mode="fis_single1_zplusm", frozen_config_sha256=frozen_config_sha256,
            )
        seed_records[seed] = groups

    seed_metrics = {
        seed: {name: metrics(records) for name, records in groups.items()}
        for seed, groups in seed_records.items()
    }
    seed_effects = {
        seed: {
            "fis_model_g2_minus_g0": subtract(groups["g2"], groups["g0"]),
            "gate_on_rgb_g1_minus_g0": subtract(groups["g1"], groups["g0"]),
            "gate_on_fis_g3_minus_g2": subtract(groups["g3"], groups["g2"]),
        }
        for seed, groups in seed_metrics.items()
    }
    for seed in SEEDS:
        seed_effects[seed]["interaction"] = subtract(
            seed_effects[seed]["gate_on_fis_g3_minus_g2"],
            seed_effects[seed]["gate_on_rgb_g1_minus_g0"],
        )
    mean_metrics, std_metrics = aggregate_seed_metrics(seed_metrics)
    ci95_metrics = confidence_intervals_95(mean_metrics, std_metrics)
    mean_effects = {
        "fis_model_g2_minus_g0": subtract(mean_metrics["g2"], mean_metrics["g0"]),
        "gate_on_rgb_g1_minus_g0": subtract(mean_metrics["g1"], mean_metrics["g0"]),
        "gate_on_fis_g3_minus_g2": subtract(mean_metrics["g3"], mean_metrics["g2"]),
    }
    mean_effects["interaction"] = subtract(
        mean_effects["gate_on_fis_g3_minus_g2"],
        mean_effects["gate_on_rgb_g1_minus_g0"],
    )
    positive_seeds = [
        seed
        for seed in SEEDS
        if seed_metrics[seed]["g3"]["sr"] > seed_metrics[seed]["g0"]["sr"]
        or seed_metrics[seed]["g3"]["spl"] > seed_metrics[seed]["g0"]["spl"]
    ]
    gates = {
        "mean_sr_at_least_plus_1pp": (
            mean_metrics["g3"]["sr"] - mean_metrics["g0"]["sr"] >= 0.01
        ),
        "mean_spl_not_lower": mean_metrics["g3"]["spl"] >= mean_metrics["g0"]["spl"],
        "at_least_two_of_three_positive_sr_or_spl": len(positive_seeds) >= 2,
        "mean_ne_not_worse": mean_metrics["g3"]["ne"] <= mean_metrics["g0"]["ne"],
        "strict_full_pairing": True,
        "all_formal_videos_nonempty": bool(args.require_video),
    }
    paired_action_rows = {
        str(seed): {
            "fis_model_g2_vs_g0": paired_episode_action_diff(
                seed_records[seed]["g2"], seed_records[seed]["g0"]
            ),
            "gate_g1_approved_vs_g0_raw": paired_episode_action_diff(
                seed_records[seed]["g1"],
                seed_records[seed]["g0"],
                left_field="approved_action",
                right_field="raw_action",
            ),
            "gate_g3_approved_trace_vs_g2_raw": paired_episode_action_diff(
                seed_records[seed]["g3"],
                seed_records[seed]["g2"],
                left_field="approved_action",
                right_field="raw_action",
            ),
        }
        for seed in SEEDS
    }
    paired_action_digests = {
        seed: {
            comparison: canonical_json_sha(rows)
            for comparison, rows in comparisons.items()
        }
        for seed, comparisons in paired_action_rows.items()
    }
    payload = {
        "schema": "nav3r-correctnav-fis-multiseed-formal-summary/v1",
        "status": "accepted" if all(gates.values()) else "needs_optimization",
        "strictly_paired": True,
        "episode_count_per_group": len(reference),
        "seeds": list(SEEDS),
        "evaluation_seed": evaluation_seed,
        "baseline_seed_protocol": {
            "g0_g1_model_seed": 42,
            "g0_g1_executed_once_each": True,
            "g0_g1_seed_invariant_reused_for_fis_seed_pairing": True,
            "independent_fis_model_seeds": list(SEEDS),
            "arithmetic_mean_semantics": (
                "G0/G1 are deterministic shared baselines repeated in each paired "
                "seed panel; G2/G3 are independently trained for seeds 42,123,777"
            ),
        },
        "per_seed_metrics": seed_metrics,
        "per_seed_effects": seed_effects,
        "arithmetic_mean_metrics": mean_metrics,
        "sample_standard_deviation_metrics": std_metrics,
        "arithmetic_mean_95pct_confidence_intervals": ci95_metrics,
        "arithmetic_mean_effects": mean_effects,
        "positive_seeds_sr_or_spl": positive_seeds,
        "acceptance_gates": gates,
        "inference_repeatability": (
            repeatability_evidence if frozen_config_sha256 is not None else None
        ),
        "evaluation_protocol_attestation": (
            protocol_evidence if frozen_config_sha256 is not None else None
        ),
        "policy_runtime_profile": (
            runtime_profile_evidence if frozen_config_sha256 is not None else None
        ),
        "shared_correctnav_rgb_runtime_alignment": (
            rgb_alignment_evidence if frozen_config_sha256 is not None else None
        ),
        "fis_peft_rgb_runtime_alignment": (
            fis_alignment_evidence if frozen_config_sha256 is not None else None
        ),
        "frozen_config": (
            {"path": str(args.frozen_config.resolve()), "sha256": frozen_config_sha256}
            if args.frozen_config is not None
            else None
        ),
        "action_differences": {
            str(seed): {
                "fis_model_g2_vs_g0": action_diff(
                    seed_records[seed]["g2"], seed_records[seed]["g0"]
                ),
                "gate_g1_approved_vs_g0_raw": action_diff(
                    seed_records[seed]["g1"],
                    seed_records[seed]["g0"],
                    left_field="approved_action",
                    right_field="raw_action",
                ),
                "gate_g3_approved_trace_vs_g2_raw": action_diff(
                    seed_records[seed]["g3"],
                    seed_records[seed]["g2"],
                    left_field="approved_action",
                    right_field="raw_action",
                ),
            }
            for seed in SEEDS
        },
        "paired_episode_action_differences": paired_action_rows,
        "paired_episode_action_difference_sha256": paired_action_digests,
        "failure_samples_g3": {
            str(seed): failure_samples(seed_records[seed]["g3"])
            for seed in SEEDS
        },
        "source_jsonl": {
            "g0": [str(path.resolve()) for path in args.g0],
            "g1": [str(path.resolve()) for path in args.g1],
            **{
                f"seed{seed}_{group}": [
                    str(path.resolve())
                    for path in getattr(args, f"seed{seed}_{group}")
                ]
                for seed in SEEDS
                for group in ("g2", "g3")
            },
        },
    }
    atomic_json(args.output_json, payload)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["seed", "group", *METRICS])
        writer.writeheader()
        for seed in SEEDS:
            for group in ("g0", "g1", "g2", "g3"):
                writer.writerow(
                    {"seed": seed, "group": group, **seed_metrics[seed][group]}
                )
        for label, values in (("mean", mean_metrics), ("std", std_metrics)):
            for group in ("g0", "g1", "g2", "g3"):
                writer.writerow({"seed": label, "group": group, **values[group]})
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
