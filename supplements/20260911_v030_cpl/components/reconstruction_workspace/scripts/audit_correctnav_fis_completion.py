#!/usr/bin/env python3
"""Final requirement-by-requirement audit for the CorrectNav/FIS experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.summarize_correctnav_fis_a0_a7_val_seen import (
    DEFINITIONS as A0_A7_DEFINITIONS,
    expected_protocol_contracts,
)
from scripts.select_correctnav_fis_gate_val_seen import (
    validate_gate_selection_ranking,
    validate_gate_selection_source_replay,
)
from scripts.select_correctnav_fis_val_seen import (
    validate_selection_ranking,
    validate_selection_source_replay,
)
from scripts.audit_correctnav_fis_fastdtw_compat import static_tree_record
from nav3r.navigation.r2r_closed_loop import (
    VLNCE_FASTDTW_RADIUS,
    VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
    VLNCE_FASTDTW_VERSION,
    VLNCE_NDTW_BACKEND,
)


PREPARATION_SHA256 = (
    "af0370622979b2d81d81ab5df12bc6e514e084c11a52f982b7ce569668292f9d"
)
SEEDS = (42, 123, 777)
EXPECTED_CACHE_EPISODES = {"train": 10819, "val_seen": 778}
EXPECTED_CACHE_FRAMES = {"train": 516503, "val_seen": 38154}
EXPECTED_FORMAL_EPISODES = 1839
EXPECTED_FORMAL_TRIALS = 8
FORMAL_GROUPS = ("g0", "g1", "g2", "g3")
FORMAL_METRICS = (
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
FORMAL_EFFECTS = (
    "fis_model_g2_minus_g0",
    "gate_on_rgb_g1_minus_g0",
    "gate_on_fis_g3_minus_g2",
    "interaction",
)
FORMAL_ACTION_DIFFERENCES = (
    "fis_model_g2_vs_g0",
    "gate_g1_approved_vs_g0_raw",
    "gate_g3_approved_trace_vs_g2_raw",
)
PRIMARY_METRICS_FOR_DELIVERY = (
    "sr", "spl", "ne", "os", "ndtw", "sdtw",
    "collision_episode_rate", "collision_per_step_rate", "mean_steps",
    "action_override_rate",
)
GOAL_AUXILIARY_CONTRACT = {
    "visibility_proxy_classes": 2,
    "relative_direction_bins": 8,
    "distance_bins": 5,
    "distance_edges_m": [1.0, 3.0, 5.0, 10.0],
    "goal_coordinates_exposed_as_model_input": False,
}
DEPTH_CONTRACT = {
    "checkpoint_sha256": "f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a",
    "encoder_input_size": 256,
    "tokens_per_frame": 16,
    "token_dim": 128,
    "encoder_frozen_bitwise_unchanged": True,
}
POINT_CONTRACT = {
    "zplusm_weights_sha256": "68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1",
    "sonata_checkpoint_sha256": "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50",
    "tokens_per_snapshot": 64,
    "token_dim": 1088,
    "slow_interval": 4,
    "max_window_frames": 8,
    "minimum_required_trusted_voxels": 128,
    "insufficient_snapshot_policy": "skip refresh and retain the latest earlier causal point memory; never lower the trusted-voxel threshold",
    "all_invalid_route_policy": "retain full episode with point tokens masked; never lower geometric validity thresholds",
    "future_frame_leakage": False,
    "sonata_frozen_bitwise_unchanged": True,
}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_json_sha(payload: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def file_record(path: Path, expected: Mapping[str, Any] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"required nonempty artifact is missing: {resolved}")
    result = {
        "path": str(resolved),
        "bytes": resolved.stat().st_size,
        "sha256": file_sha(resolved),
    }
    if expected is not None:
        for key in ("path", "bytes", "sha256"):
            if key in expected and result[key] != expected[key]:
                raise RuntimeError(
                    f"artifact {key} mismatch for {resolved}: {result[key]} != {expected[key]}"
                )
    return result


def tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"checkpoint directory is empty: {root.resolve()}")
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode("utf-8"))
        digest.update(bytes.fromhex(file_sha(path)))
    return digest.hexdigest()


def checkpoint_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved.is_file():
        return {
            "path": str(resolved), "kind": "file",
            "sha256": file_sha(resolved), "bytes": resolved.stat().st_size,
        }
    if resolved.is_dir():
        return {
            "path": str(resolved), "kind": "directory",
            "tree_sha256": tree_sha(resolved),
            "file_count": sum(item.is_file() for item in resolved.rglob("*")),
        }
    raise FileNotFoundError(resolved)


def require_lineage_record(record: Any) -> Path:
    if not isinstance(record, Mapping) or not record.get("path"):
        raise RuntimeError("training lineage contains no artifact record")
    path = Path(str(record["path"])).resolve()
    if checkpoint_record(path) != dict(record):
        raise RuntimeError(f"training lineage artifact changed: {path}")
    return path


def verify_training_lineage(result_path: Path, stage: str, seed: int) -> None:
    payload = load_json(result_path)
    gradient = payload.get("gradient_audit", {})
    required_groups = set(gradient.get("required_groups", []))
    common_required_groups = {
        "rgb_projector", "depth_projector", "point_projector",
        "language_rgb_alignment_projector", "slow_memory_bridge",
        "previous_memory_gate", "goal_auxiliary_heads", "memory_boundary",
    }
    forbidden_groups = set(gradient.get("forbidden_groups", []))
    frozen = payload.get("frozen_parameter_audit", {})
    vision = payload.get("vision_tower_runtime_audit", {})
    if (
        payload.get("status") != "complete"
        or payload.get("stage") != stage
        or int(payload.get("seed", -1)) != seed
        or payload.get("selection_split") != "val_seen"
        or payload.get("val_unseen_loaded") is not False
        or payload.get("answer_target_tokens_used_by_slow_or_fast_policy") is not False
        or payload.get("recurrent_slow_memory_training") is not True
        or int(payload.get("val_seen_samples", 0)) < 38154
        or int(payload.get("checkpoint_val_seen_samples", 0)) != 778
        or int(payload.get("checkpoint_val_seen_episode_count", 0)) != 778
        or gradient.get("status") != "passed"
        or frozen.get("status") != "passed"
        or frozen.get("bitwise_unchanged") is not True
        or frozen.get("before") != frozen.get("after")
        or vision.get("status") != "passed"
        or vision.get("vision_dtype") != "torch.bfloat16"
        or vision.get("input_dtype") != vision.get("vision_dtype")
        or vision.get("input_device") != vision.get("vision_device")
        or vision.get("device_matches_rgb_projector") is not True
        or vision.get("dtype_matches_rgb_projector") is not True
        or vision.get("rgb_projector_device_is_uniform") is not True
        or vision.get("rgb_projector_dtype_is_uniform") is not True
        or vision.get("vision_parameters_frozen") is not True
        or vision.get("vision_tower_eval_mode") is not True
        or vision.get("eval_reasserted_after_model_train") is not True
        or int(vision.get("vision_parameter_count", 0)) <= 0
        or not common_required_groups.issubset(required_groups)
    ):
        raise RuntimeError(f"training lineage stage/seed mismatch: {result_path.resolve()}")
    lineage = payload.get("initialization_lineage")
    if not isinstance(lineage, Mapping):
        raise RuntimeError(f"training lineage is missing: {result_path.resolve()}")
    if stage == "projector_warmup":
        alignment = payload.get("best_projector_alignment_audit", {})
        scope = payload.get("stage_trainability", {})
        if (
            dict(lineage) != {"parent_stage": None, "artifacts": {}}
            or "fast_action_head" in required_groups
            or forbidden_groups != {"fast_action_head", "lora"}
            or scope.get("projector_warmup_action_head_frozen") is not True
            or alignment.get("status") != "passed"
            or int(alignment.get("sample_count", 0)) < 128
        ):
            raise RuntimeError(f"projector warmup has an unexpected parent: {result_path.resolve()}")
        return
    lora_checkpoint = payload.get("lora_checkpoint_audit", {})
    if (
        lora_checkpoint.get("status") != "passed"
        or int(lora_checkpoint.get("lora_tensor_count", 0)) <= 0
        or int(lora_checkpoint.get("rgb_projector_tensor_count", 0)) <= 0
        or lora_checkpoint.get(
            "learned_rgb_projector_deployed_via_peft_modules_to_save"
        )
        is not True
    ):
        raise RuntimeError(
            f"training lineage PEFT deployment audit failed: {result_path.resolve()}"
        )
    if not {"lora", "fast_action_head"}.issubset(required_groups):
        raise RuntimeError(f"SFT gradient scope is incomplete: {result_path.resolve()}")
    parent_stage = "projector_warmup" if stage == "lora_sft" else "lora_sft"
    parent_seed = 42 if stage == "lora_sft" else seed
    if lineage.get("parent_stage") != parent_stage or int(lineage.get("parent_seed", -1)) != parent_seed:
        raise RuntimeError(f"training lineage parent mismatch: {result_path.resolve()}")
    parent_result = require_lineage_record(lineage.get("parent_training_result"))
    parent_best = parent_result.parent / "best"
    expected = (
        {"initial_adapter": parent_best / "fis_adapter.pt", "initial_rgb_projector": parent_best / "rgb_projector.pt"}
        if stage == "lora_sft"
        else {"initial_adapter": parent_best / "fis_adapter.pt", "initial_lora": parent_best / "lora"}
    )
    artifacts = lineage.get("artifacts", {})
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(expected):
        raise RuntimeError(f"training lineage artifact set mismatch: {result_path.resolve()}")
    for name, expected_path in expected.items():
        if require_lineage_record(artifacts[name]) != expected_path.resolve():
            raise RuntimeError(f"training lineage path mismatch for {name}: {result_path.resolve()}")
    verify_training_lineage(parent_result, parent_stage, parent_seed)


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON object required: {path.resolve()}")
    return payload


def complete_json(path: Path, schema: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    payload = load_json(path)
    if payload.get("status") != "complete":
        raise RuntimeError(f"artifact is not complete: {path.resolve()}")
    if schema is not None and payload.get("schema") != schema:
        raise RuntimeError(f"schema mismatch for {path.resolve()}")
    return payload, file_record(path)


def require_selection(path: Path) -> dict[str, Any]:
    payload, record = complete_json(path)
    if (
        payload.get("selection_split") != "val_seen"
        or payload.get("val_unseen_loaded") is not False
        or int(payload.get("evaluation_seed", -1)) != 42
        or int(payload.get("num_shards", -1)) != 6
        or payload.get("strictly_paired") is not True
    ):
        raise RuntimeError(f"selection leakage proof failed: {path.resolve()}")
    if payload.get("schema") == "nav3r-correctnav-fis-val-seen-gate-selection/v1":
        ranking_audit = validate_gate_selection_ranking(payload)
        replay_audit = validate_gate_selection_source_replay(
            payload, expected_episodes=778
        )
        expected_candidate_count = 3
        audits = [payload.get("g0_evaluation_protocol_audit", {})] + [
            candidate.get("evaluation_protocol_audit", {})
            for candidate in payload.get("candidates", [])
        ]
    else:
        ranking_audit = validate_selection_ranking(payload)
        replay_audit = validate_selection_source_replay(
            payload, expected_episodes=778
        )
        expected_candidate_count = (
            3 if payload.get("selection_kind") == "scheduler" else 2
        )
        common = payload.get("common_evaluation_protocol_audits", {})
        audits = list(common.values()) if isinstance(common, Mapping) else []
        for candidate in payload.get("candidates", []):
            per_seed = candidate.get("evaluation_protocol_audits", {})
            for seed_audits in per_seed.values():
                audits.extend(seed_audits.values())
    source = payload.get("source_specification")
    if not isinstance(source, Mapping):
        raise RuntimeError(f"selection source specification is missing: {path.resolve()}")
    file_record(Path(str(source.get("path", ""))), source)
    if (
        payload.get("selection_ranking_audit") != ranking_audit
        or payload.get("selection_source_replay_audit") != replay_audit
        or int(ranking_audit.get("candidate_count", -1))
        != expected_candidate_count
    ):
        raise RuntimeError(f"selection ranking proof failed: {path.resolve()}")
    paired_profile = {
        "prediction_horizon": 4,
        "execution_chunk": 1,
        "max_history_frames": 8,
        "history_sampling_profile": "rolling_recent",
        "max_reconstruction_frames": 8,
        "max_steps": 162,
        "success_distance_m": 3.0,
        "sensor_size": 384,
        "rgb_hfov_deg": 120.0,
        "max_new_tokens": 128,
        "prompt_profile": "paired_fis",
        "rgb_preprocess_profile": "habitat_rgb_native",
        "semantic_pixel_dtype": "torch.bfloat16",
        "generation_cuda_autocast": False,
        "attention_implementation": "sdpa",
        "official_reference_attention_implementation": None,
        "attention_backend_deviation_reason": None,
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
    if not audits or any(
        audit.get("status") != "passed"
        or any(audit.get(key) != value for key, value in paired_profile.items())
        or audit.get("action_decoder")
        != (
            "fis_fast_action_head"
            if str(audit.get("policy_mode", "")).startswith("fis_")
            else "correctnav_autoregressive_text"
        )
        or audit.get("effective_max_new_tokens")
        != (
            None
            if str(audit.get("policy_mode", "")).startswith("fis_")
            else 128
        )
        or audit.get("action_parser_profile")
        != (
            "fis_fast_action_head_argmax"
            if str(audit.get("policy_mode", "")).startswith("fis_")
            else "nav3r_global_regex_limit_prediction_horizon"
        )
        or audit.get("dtw_metric_recomputation")
        != {
            "status": "passed",
            "episode_count": 778,
            "backend": VLNCE_NDTW_BACKEND,
            "fastdtw_version": VLNCE_FASTDTW_VERSION,
            "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
            "fastdtw_source_archive_sha256": (
                VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
            ),
            "reference_source": "r2r_v1_3_episode_reference_path",
            "success_distance_m": 3.0,
        }
        for audit in audits
    ):
        raise RuntimeError(f"selection evaluation protocol proof failed: {path.resolve()}")
    return record


def require_training(path: Path, stage: str, seed: int) -> dict[str, Any]:
    payload, record = complete_json(path)
    gradient_audit = payload.get("gradient_audit", {})
    required_groups = set(gradient_audit.get("required_groups", []))
    common_required_groups = {
        "rgb_projector", "depth_projector", "point_projector",
        "language_rgb_alignment_projector", "slow_memory_bridge",
        "previous_memory_gate", "goal_auxiliary_heads", "memory_boundary",
    }
    forbidden_groups = set(gradient_audit.get("forbidden_groups", []))
    stage_trainability = payload.get("stage_trainability", {})
    frozen_audit = payload.get("frozen_parameter_audit", {})
    vision_audit = payload.get("vision_tower_runtime_audit", {})
    if (
        payload.get("stage") != stage
        or int(payload.get("seed", -1)) != seed
        or payload.get("selection_split") != "val_seen"
        or payload.get("val_unseen_loaded") is not False
        or gradient_audit.get("status") != "passed"
        or payload.get("recurrent_slow_memory_training") is not True
        or int(payload.get("val_seen_samples", 0)) < 38154
        or int(payload.get("checkpoint_val_seen_samples", 0)) != 778
        or int(payload.get("checkpoint_val_seen_episode_count", 0)) != 778
        or payload.get("answer_target_tokens_used_by_slow_or_fast_policy") is not False
        or frozen_audit.get("status") != "passed"
        or frozen_audit.get("bitwise_unchanged") is not True
        or frozen_audit.get("before") != frozen_audit.get("after")
        or vision_audit.get("status") != "passed"
        or vision_audit.get("vision_dtype") != "torch.bfloat16"
        or vision_audit.get("input_dtype") != vision_audit.get("vision_dtype")
        or vision_audit.get("input_device") != vision_audit.get("vision_device")
        or vision_audit.get("device_matches_rgb_projector") is not True
        or vision_audit.get("dtype_matches_rgb_projector") is not True
        or vision_audit.get("rgb_projector_device_is_uniform") is not True
        or vision_audit.get("rgb_projector_dtype_is_uniform") is not True
        or vision_audit.get("vision_parameters_frozen") is not True
        or vision_audit.get("vision_tower_eval_mode") is not True
        or vision_audit.get("eval_reasserted_after_model_train") is not True
        or int(vision_audit.get("vision_parameter_count", 0)) <= 0
        or not common_required_groups.issubset(required_groups)
    ):
        raise RuntimeError(f"training audit failed: {path.resolve()}")
    if stage == "projector_warmup":
        alignment = payload.get("best_projector_alignment_audit", {})
        if (
            "fast_action_head" in required_groups
            or forbidden_groups != {"fast_action_head", "lora"}
            or stage_trainability.get("projector_warmup_action_head_frozen") is not True
            or not any(
                name.startswith("fast_action_head.")
                for name in stage_trainability.get("adapter_frozen_parameters", [])
            )
            or alignment.get("status") != "passed"
            or int(alignment.get("sample_count", 0)) < 128
            or alignment.get("goal_auxiliary_labels_are_supervision_only") is not True
            or alignment.get("goal_coordinates_exposed_as_model_input") is not False
        ):
            raise RuntimeError(
                f"projector warmup did not freeze the action head: {path.resolve()}"
            )
    else:
        lora_checkpoint = payload.get("lora_checkpoint_audit", {})
        if (
            not {"lora", "fast_action_head"}.issubset(required_groups)
            or lora_checkpoint.get("status") != "passed"
            or int(lora_checkpoint.get("lora_tensor_count", 0)) <= 0
            or int(lora_checkpoint.get("rgb_projector_tensor_count", 0)) <= 0
            or lora_checkpoint.get(
                "learned_rgb_projector_deployed_via_peft_modules_to_save"
            )
            is not True
        ):
            raise RuntimeError(
                f"SFT gradient/PEFT deployment scope is incomplete: {path.resolve()}"
            )
    verify_training_lineage(path, stage, seed)
    trial_root = path.parent
    best = trial_root / "best"
    for name in ("fis_adapter.pt", "rgb_projector.pt"):
        file_record(best / name)
    if stage in {"lora_sft", "flywheel_sft"}:
        if not (best / "lora").is_dir() or not any((best / "lora").rglob("*")):
            raise RuntimeError(f"LoRA checkpoint is missing: {best / 'lora'}")
    return record


def verify_cache(root: Path) -> dict[str, Any]:
    status_root = root / "runtime/correctnav/status/formal_20260811"
    feature_root = root / "runtime/correctnav/fis_cache/features/index"
    validation_root = root / "runtime/correctnav/fis_cache/validation"
    cache_status, status_record = complete_json(
        status_root / "correctnav_fis_cache_pipeline.json",
        "nav3r-correctnav-fis-cache-pipeline-status/v1",
    )
    result: dict[str, Any] = {
        "pipeline_status": status_record,
        "pipeline_stage": cache_status.get("stage"),
        "feature_indices": {},
        "validations": {},
    }
    for split, expected_count in EXPECTED_CACHE_EPISODES.items():
        manifest_path = feature_root / f"{split}_manifest.json"
        manifest, record = complete_json(manifest_path)
        if (
            manifest.get("split") != split
            or int(manifest.get("episode_count", -1)) != expected_count
            or manifest.get("future_frame_leakage") is not False
            or manifest.get("sample_count") != manifest.get("unique_sample_identity_count")
            or manifest.get("goal_auxiliary_supervision") != GOAL_AUXILIARY_CONTRACT
        ):
            raise RuntimeError(f"feature index audit failed: {manifest_path}")
        file_record(
            Path(manifest["sample_index"]),
            {"sha256": manifest["sample_index_sha256"]},
        )
        result["feature_indices"][split] = record
        for stage in ("rgbd", "depth", "point"):
            path = validation_root / f"{stage}_{split}.json"
            validation, validation_record = complete_json(path)
            if (
                validation.get("stage") != stage
                or validation.get("split") != split
                or int(validation.get("episode_count", -1)) != expected_count
                or int(validation.get("frame_count", -1))
                != EXPECTED_CACHE_FRAMES[split]
                or validation.get("future_frame_leakage") is not False
            ):
                raise RuntimeError(f"cache validation audit failed: {path}")
            index_path = Path(str(validation.get("index_jsonl", "")))
            file_record(index_path, {"sha256": validation.get("index_sha256")})
            result_json = validation.get("result_json", [])
            if len(result_json) != 6:
                raise RuntimeError(f"cache result shard count failed: {path}")
            for result_entry in result_json:
                file_record(
                    Path(str(result_entry.get("path", ""))),
                    {"sha256": result_entry.get("sha256")},
                )
            if stage == "rgbd":
                if int(validation.get("result_requested_episode_count", -1)) != expected_count:
                    raise RuntimeError(f"RGB-D episode accounting failed: {path}")
            else:
                if (
                    int(validation.get("route_reference_count", -1)) != expected_count
                    or int(validation.get("shared_route_count", 0)) <= 0
                    or validation.get("shared_route_count")
                    != validation.get("result_route_count")
                    or int(validation.get("validated_token_payload_count", 0)) <= 0
                ):
                    raise RuntimeError(f"shared cache lineage accounting failed: {path}")
            if stage == "depth" and validation.get("depth_contract") != DEPTH_CONTRACT:
                raise RuntimeError(f"depth cache contract failed: {path}")
            if stage == "point" and (
                validation.get("point_contract") != POINT_CONTRACT
                or int(validation.get("snapshot_count", 0)) <= 0
                or int(validation.get("skipped_snapshot_count", -1)) < 0
                or int(validation.get("masked_route_reference_count", -1)) < 0
            ):
                raise RuntimeError(f"point cache contract failed: {path}")
            result["validations"][f"{stage}_{split}"] = validation_record
    return result


def verify_baseline_and_selection(root: Path) -> dict[str, Any]:
    eval_root = root / "runtime/correctnav/fis_evaluation"
    selection_root = root / "runtime/correctnav/val_seen_selection"
    result: dict[str, Any] = {"baselines": {}, "selections": {}}
    environment_path = (
        root
        / "runtime/correctnav/status/formal_20260811/correctnav_fis_environment_recovery_audit.json"
    )
    environment, environment_record = complete_json(
        environment_path,
        "nav3r-correctnav-fis-environment-recovery-audit/v1",
    )
    if (
        environment.get("gpu_work_launched") is not False
        or environment.get("failures") != []
        or environment.get("preparation_manifest", {}).get("observed_sha256")
        != PREPARATION_SHA256
        or environment.get("experiment_runtime_lock", {}).get("status")
        != "passed"
    ):
        raise RuntimeError("fixed environment recovery audit failed")
    result["environment_recovery"] = environment_record
    remote_tests_path = (
        root
        / "runtime/correctnav/status/formal_20260811/correctnav_fis_final_remote_tests.json"
    )
    remote_tests, remote_tests_record = complete_json(
        remote_tests_path, "nav3r-correctnav-fis-final-remote-tests/v1"
    )
    expected_test_targets = [
        str((root / "tests").resolve()),
        str((root / "nav3r/tests/test_correctnav_bridge.py").resolve()),
        str((root / "nav3r/tests/test_r2r_closed_loop.py").resolve()),
    ]
    if (
        int(remote_tests.get("passed", 0)) < 75
        or int(remote_tests.get("failed", -1)) != 0
        or remote_tests.get("gpu_used") is not False
        or remote_tests.get("test_targets") != expected_test_targets
    ):
        raise RuntimeError("final remote CPU-only regression test gate failed")
    result["final_remote_cpu_tests"] = remote_tests_record
    expected_baselines = {
        "official4": ("val_seen_rgb_official4_seed42", "RGB_OFFICIAL4", "official4"),
        "g0": ("val_seen_G0_seed42", "G0", "single1"),
    }
    for label, (trial, group_label, mode) in expected_baselines.items():
        path = eval_root / trial / "group_summary.json"
        payload, record = complete_json(
            path, "nav3r-correctnav-fis-evaluation-group-summary/v1"
        )
        if (
            payload.get("split") != "val_seen"
            or payload.get("val_unseen_loaded") is not False
            or payload.get("group_label") != group_label
            or payload.get("policy_mode") != mode
            or int(payload.get("model_seed", -1)) != 42
            or int(payload.get("evaluation_seed", -1)) != 42
            or int(payload.get("episode_count", -1)) != 778
            or float(payload.get("invalid_action_rate", 1.0)) != 0.0
        ):
            raise RuntimeError(f"baseline reproduction audit failed: {path}")
        protocol = payload.get("evaluation_attestation", {}).get("payload", {})
        expected_protocol = (
            {
                "prediction_horizon": 6,
                "execution_chunk": 4,
                "max_history_frames": 12,
                "history_sampling_profile": (
                    "correctnav_eval_vln_r2r_6_np_linspace_dtype_int"
                ),
                "sensor_size": 1024,
                "max_new_tokens": 4096,
                "prompt_profile": "correctnav_eval_vln_r2r_6",
                "rgb_preprocess_profile": (
                    "correctnav_eval_vln_r2r_6_bgr2rgb_cv2_384"
                ),
                "semantic_pixel_dtype": "torch.float16",
                "generation_cuda_autocast": True,
                "action_decoder": "correctnav_autoregressive_text",
                "action_parser_profile": (
                    "correctnav_eval_vln_r2r_6_first_four_csv_fields"
                ),
                "effective_max_new_tokens": 4096,
                "attention_implementation": "sdpa",
                "official_reference_attention_implementation": (
                    "flash_attention_2"
                ),
                "attention_backend_deviation_reason": (
                    "flash_attn_not_installed_in_fixed_remote_environment"
                ),
            }
            if label == "official4"
            else {
                "prediction_horizon": 4,
                "execution_chunk": 1,
                "max_history_frames": 8,
                "history_sampling_profile": "rolling_recent",
                "sensor_size": 384,
                "max_new_tokens": 128,
                "prompt_profile": "paired_fis",
                "rgb_preprocess_profile": "habitat_rgb_native",
                "semantic_pixel_dtype": "torch.bfloat16",
                "generation_cuda_autocast": False,
                "action_decoder": "correctnav_autoregressive_text",
                "action_parser_profile": (
                    "nav3r_global_regex_limit_prediction_horizon"
                ),
                "effective_max_new_tokens": 128,
                "attention_implementation": "sdpa",
                "official_reference_attention_implementation": None,
                "attention_backend_deviation_reason": None,
            }
        )
        expected_protocol.update(
            {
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
                "ndtw_success_distance_m": 3.0,
            }
        )
        mismatch = {
            key: {"expected": value, "recorded": protocol.get(key)}
            for key, value in expected_protocol.items()
            if protocol.get(key) != value
        }
        sources = protocol.get("source_sha256", {})
        expected_official_source_sha = file_sha(
            root / "third_party/CorrectNav/eval_vln_r2r_6.py"
        )
        if sources.get("correctnav_official_evaluator") != expected_official_source_sha:
            mismatch["source_sha256.correctnav_official_evaluator"] = {
                "expected": expected_official_source_sha,
                "recorded": sources.get("correctnav_official_evaluator"),
            }
        if mismatch:
            raise RuntimeError(
                f"baseline protocol profile audit failed: {path}: {mismatch}"
            )
        dtw_recomputation = payload.get("evaluation_protocol_audit", {}).get(
            "dtw_metric_recomputation"
        )
        if dtw_recomputation != {
            "status": "passed",
            "episode_count": 778,
            "backend": VLNCE_NDTW_BACKEND,
            "fastdtw_version": VLNCE_FASTDTW_VERSION,
            "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
            "fastdtw_source_archive_sha256": (
                VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
            ),
            "reference_source": "r2r_v1_3_episode_reference_path",
            "success_distance_m": 3.0,
        }:
            raise RuntimeError(
                f"baseline DTW recomputation audit failed: {path}: "
                f"{dtw_recomputation}"
            )
        runtime_profile = payload.get("policy_runtime_profile_audit", {})
        expected_runtime = {
            "status": "passed",
            "prompt_profile": expected_protocol["prompt_profile"],
            "pixel_values_dtype": expected_protocol["semantic_pixel_dtype"],
            "generation_cuda_autocast": expected_protocol[
                "generation_cuda_autocast"
            ],
            "action_decoder": expected_protocol["action_decoder"],
            "action_parser_profile": expected_protocol[
                "action_parser_profile"
            ],
            "effective_max_new_tokens": expected_protocol[
                "effective_max_new_tokens"
            ],
            "history_sampling_profile": expected_protocol[
                "history_sampling_profile"
            ],
            "max_history_frames": expected_protocol["max_history_frames"],
            "attention_implementation": expected_protocol[
                "attention_implementation"
            ],
        }
        runtime_mismatch = {
            key: {"expected": value, "recorded": runtime_profile.get(key)}
            for key, value in expected_runtime.items()
            if runtime_profile.get(key) != value
        }
        if int(runtime_profile.get("trace_count", 0)) <= 0:
            runtime_mismatch["trace_count"] = {
                "expected": "positive",
                "recorded": runtime_profile.get("trace_count"),
            }
        if runtime_mismatch:
            raise RuntimeError(
                f"baseline actual runtime profile audit failed: {path}: "
                f"{runtime_mismatch}"
            )
        result["baselines"][label] = record
    for name in ("gate_selection", "initial_sft_selection", "final_selection"):
        result["selections"][name] = require_selection(selection_root / f"{name}.json")
    return result


def verify_training_and_flywheel(root: Path, final_selection: Mapping[str, Any]) -> dict[str, Any]:
    trial_root = root / "runtime/correctnav/fis_trials"
    flywheel_root = root / "runtime/correctnav/fis_flywheel"
    result: dict[str, Any] = {"training": {}, "flywheel": {}}
    result["training"]["projector_warmup"] = require_training(
        trial_root / "correctnav_fis_projector_warmup_seed42_v1/result.json",
        "projector_warmup",
        42,
    )
    selected_round = int(final_selection["selected_candidate"].get("flywheel_round", 0))
    if selected_round not in {0, 1}:
        raise RuntimeError(f"unexpected selected flywheel round: {selected_round}")
    for seed in SEEDS:
        result["training"][f"lora_sft_seed{seed}"] = require_training(
            trial_root / f"correctnav_fis_lora_sft_seed{seed}_v1/result.json",
            "lora_sft",
            seed,
        )
        result["training"][f"flywheel_sft_seed{seed}"] = require_training(
            trial_root / f"correctnav_fis_flywheel_sft_seed{seed}_round1/result.json",
            "flywheel_sft",
            seed,
        )
        validation_path = flywheel_root / f"flywheel_round1_seed{seed}/validation.json"
        validation, record = complete_json(validation_path)
        if (
            validation.get("split") != "train"
            or validation.get("val_seen_loaded") is not False
            or validation.get("val_unseen_loaded") is not False
            or int(validation.get("episode_count", -1)) != 10819
            or int(validation.get("correction_samples", 0)) <= 0
            or int(validation.get("episode_errors", -1)) != 0
        ):
            raise RuntimeError(f"flywheel audit failed: {validation_path}")
        result["flywheel"][str(seed)] = record
    result["selected_flywheel_round"] = selected_round
    return result


def verify_delivery_manifest(
    delivery: Mapping[str, Any],
    *,
    expected_episodes: int = EXPECTED_FORMAL_EPISODES,
    expected_trials: int = EXPECTED_FORMAL_TRIALS,
    expected_val_seen_episodes: int = EXPECTED_CACHE_EPISODES["val_seen"],
) -> dict[str, Any]:
    if (
        delivery.get("status") != "complete"
        or delivery.get("schema")
        != "nav3r-correctnav-fis-lightweight-formal-delivery/v1"
    ):
        raise RuntimeError("lightweight delivery manifest is incomplete")
    for record in delivery["artifacts"].values():
        file_record(Path(record["path"]), record)
    for records in delivery["source_jsonl"].values():
        for record in records:
            file_record(Path(record["path"]), record)
    baselines = delivery.get("val_seen_rgb_baselines", {})
    expected_baselines = {
        "RGB_OFFICIAL4": "official4",
        "G0": "single1",
    }
    if set(baselines) != set(expected_baselines):
        raise RuntimeError("lightweight delivery omits val_seen RGB baselines")
    for label, mode in expected_baselines.items():
        record = baselines[label]
        summary_path = Path(record["summary"]["path"])
        file_record(summary_path, record["summary"])
        summary_payload = load_json(summary_path)
        source_metrics = summary_payload.get("metrics", {})
        if (
            record.get("group_label") != label
            or record.get("policy_mode") != mode
            or int(record.get("episode_count", -1)) != expected_val_seen_episodes
            or int(record.get("model_seed", -1)) != 42
            or int(record.get("evaluation_seed", -1)) != 42
            or not set(PRIMARY_METRICS_FOR_DELIVERY).issubset(record.get("metrics", {}))
            or record.get("protocol", {}).get("status") != "passed"
            or record.get("runtime_profile", {}).get("status") != "passed"
            or summary_payload.get("schema")
            != "nav3r-correctnav-fis-evaluation-group-summary/v1"
            or summary_payload.get("status") != "complete"
            or summary_payload.get("split") != "val_seen"
            or summary_payload.get("val_unseen_loaded") is not False
            or summary_payload.get("group_label") != label
            or summary_payload.get("policy_mode") != mode
            or int(summary_payload.get("episode_count", -1))
            != expected_val_seen_episodes
            or any(
                record["metrics"].get(metric) != source_metrics.get(metric)
                for metric in PRIMARY_METRICS_FOR_DELIVERY
            )
            or record.get("protocol")
            != summary_payload.get("evaluation_protocol_audit")
            or record.get("runtime_profile")
            != summary_payload.get("policy_runtime_profile_audit")
        ):
            raise RuntimeError(f"lightweight delivery baseline is invalid: {label}")

    inventory = delivery["formal_videos"]
    if (
        inventory.get("all_nonempty") is not True
        or int(inventory.get("trial_count", -1)) != expected_trials
        or int(inventory.get("video_count", -1))
        != expected_episodes * expected_trials
    ):
        raise RuntimeError("formal video delivery inventory is incomplete")
    aggregate = hashlib.sha256()
    total_count = total_bytes = 0
    for label, expected in sorted(inventory["trials"].items()):
        trial_root = Path(expected["trial_root"])
        videos = sorted((trial_root / "videos").rglob("*.mp4"))
        sizes = [path.stat().st_size for path in videos]
        if len(videos) != expected_episodes or not sizes or min(sizes) <= 0:
            raise RuntimeError(f"formal video inventory changed for {label}")
        digest = hashlib.sha256()
        for path, size in zip(videos, sizes):
            row = (
                f"{label}\0{path.relative_to(trial_root).as_posix()}\0{size}\n"
            ).encode("utf-8")
            digest.update(row)
            aggregate.update(row)
        recorded_videos: list[Path] = []
        for jsonl_record in delivery["source_jsonl"][label]:
            with Path(jsonl_record["path"]).open("r", encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    episode = json.loads(line)
                    if episode.get("status") == "complete":
                        recorded_videos.append(
                            Path(str(episode.get("video_path") or "")).resolve()
                        )
        recorded_set = set(recorded_videos)
        on_disk_set = {path.resolve() for path in videos}
        try:
            recorded_relatives = sorted(
                path.relative_to(trial_root).as_posix()
                for path in recorded_set
            )
        except ValueError as error:
            raise RuntimeError(
                f"formal JSONL video path escaped its trial root for {label}"
            ) from error
        recorded_path_digest = hashlib.sha256(
            ("\n".join(recorded_relatives) + "\n").encode("utf-8")
        ).hexdigest()
        if (
            len(videos) != int(expected["video_count"])
            or len(recorded_videos) != expected_episodes
            or len(recorded_set) != expected_episodes
            or recorded_set != on_disk_set
            or int(expected.get("recorded_video_count", -1))
            != expected_episodes
            or sum(sizes) != int(expected["total_bytes"])
            or min(sizes) != int(expected["minimum_bytes"])
            or max(sizes) != int(expected["maximum_bytes"])
            or digest.hexdigest() != expected["path_and_size_inventory_sha256"]
            or recorded_path_digest
            != expected.get("recorded_video_path_set_sha256")
        ):
            raise RuntimeError(f"formal video metadata digest changed for {label}")
        total_count += len(videos)
        total_bytes += sum(sizes)
    if (
        total_count != int(inventory["video_count"])
        or total_bytes != int(inventory["total_bytes"])
        or aggregate.hexdigest() != inventory["path_and_size_inventory_sha256"]
    ):
        raise RuntimeError("aggregate formal video inventory digest changed")
    return {
        "formal_video_count": total_count,
        "formal_video_total_bytes": total_bytes,
        "formal_video_inventory_sha256": aggregate.hexdigest(),
        "source_jsonl_file_count": sum(len(rows) for rows in delivery["source_jsonl"].values()),
    }


def verify_formal_summary_contract(
    summary: Mapping[str, Any], *, expected_logical_shards: int
) -> dict[str, Any]:
    expected_seed_keys = {str(seed) for seed in SEEDS}
    required_metrics = set(FORMAL_METRICS)
    baseline_seed_protocol = summary.get("baseline_seed_protocol", {})
    if (
        baseline_seed_protocol.get("g0_g1_model_seed") != 42
        or baseline_seed_protocol.get("g0_g1_executed_once_each") is not True
        or baseline_seed_protocol.get(
            "g0_g1_seed_invariant_reused_for_fis_seed_pairing"
        ) is not True
        or baseline_seed_protocol.get("independent_fis_model_seeds")
        != list(SEEDS)
        or not baseline_seed_protocol.get("arithmetic_mean_semantics")
    ):
        raise RuntimeError("formal baseline seed reuse protocol is missing")
    per_seed = summary.get("per_seed_metrics", {})
    if set(per_seed) != expected_seed_keys:
        raise RuntimeError("formal summary does not contain exactly three seed panels")
    for seed, groups in per_seed.items():
        if set(groups) != set(FORMAL_GROUPS):
            raise RuntimeError(f"formal seed {seed} does not contain G0/G1/G2/G3")
        for group, metrics in groups.items():
            if not isinstance(metrics, Mapping) or set(metrics) != required_metrics:
                raise RuntimeError(
                    f"formal seed {seed} {group} metric contract is incomplete"
                )

    for section in (
        "arithmetic_mean_metrics",
        "sample_standard_deviation_metrics",
        "arithmetic_mean_95pct_confidence_intervals",
    ):
        groups = summary.get(section, {})
        if set(groups) != set(FORMAL_GROUPS):
            raise RuntimeError(f"formal summary {section} has incomplete groups")
        if any(
            not isinstance(metrics, Mapping) or set(metrics) != required_metrics
            for metrics in groups.values()
        ):
            raise RuntimeError(f"formal summary {section} has incomplete metrics")

    per_seed_effects = summary.get("per_seed_effects", {})
    if set(per_seed_effects) != expected_seed_keys:
        raise RuntimeError("formal per-seed attribution is incomplete")
    for seed, effects in per_seed_effects.items():
        if set(effects) != set(FORMAL_EFFECTS) or any(
            not isinstance(metrics, Mapping) or set(metrics) != required_metrics
            for metrics in effects.values()
        ):
            raise RuntimeError(f"formal seed {seed} attribution contract is incomplete")
    mean_effects = summary.get("arithmetic_mean_effects", {})
    if set(mean_effects) != set(FORMAL_EFFECTS) or any(
        not isinstance(metrics, Mapping) or set(metrics) != required_metrics
        for metrics in mean_effects.values()
    ):
        raise RuntimeError("formal arithmetic-mean attribution contract is incomplete")

    action_differences = summary.get("action_differences", {})
    if set(action_differences) != expected_seed_keys:
        raise RuntimeError("formal action-difference evidence is incomplete")
    required_action_fields = {
        "paired_episodes_with_any_raw_action_difference",
        "paired_episode_difference_rate",
        "aligned_steps_compared",
        "aligned_raw_action_differences",
        "aligned_raw_action_difference_rate",
        "total_trace_length_difference",
    }
    for seed, comparisons in action_differences.items():
        if set(comparisons) != set(FORMAL_ACTION_DIFFERENCES) or any(
            not isinstance(record, Mapping)
            or not required_action_fields.issubset(record)
            for record in comparisons.values()
        ):
            raise RuntimeError(
                f"formal seed {seed} action-difference evidence is incomplete"
            )

    paired_rows = summary.get("paired_episode_action_differences", {})
    paired_digests = summary.get(
        "paired_episode_action_difference_sha256", {}
    )
    expected_episode_count = int(summary.get("episode_count_per_group", -1))
    if (
        expected_episode_count <= 0
        or set(paired_rows) != expected_seed_keys
        or set(paired_digests) != expected_seed_keys
    ):
        raise RuntimeError("formal per-episode action-difference evidence is missing")
    required_row_fields = {
        "paired_identity_sha256",
        "episode_id",
        "scene_id",
        "aligned_steps_compared",
        "aligned_action_differences",
        "aligned_action_difference_rate",
        "left_trace_length",
        "right_trace_length",
        "trace_length_difference",
        "any_action_or_length_difference",
        "differing_action_pair_counts",
        "left_action_field",
        "right_action_field",
    }
    for seed in sorted(expected_seed_keys):
        comparisons = paired_rows[seed]
        digests = paired_digests[seed]
        if (
            set(comparisons) != set(FORMAL_ACTION_DIFFERENCES)
            or set(digests) != set(FORMAL_ACTION_DIFFERENCES)
        ):
            raise RuntimeError(
                f"formal seed {seed} per-episode action comparisons are incomplete"
            )
        identity_sets: list[set[str]] = []
        for comparison in FORMAL_ACTION_DIFFERENCES:
            rows = comparisons[comparison]
            aggregate = action_differences[seed][comparison]
            if (
                not isinstance(rows, list)
                or len(rows) != expected_episode_count
                or canonical_json_sha(rows) != digests[comparison]
            ):
                raise RuntimeError(
                    f"formal seed {seed} {comparison} per-episode action digest failed"
                )
            if (
                any(
                    not isinstance(row, Mapping)
                    or not required_row_fields.issubset(row)
                    or not isinstance(
                        row.get("differing_action_pair_counts"), Mapping
                    )
                    for row in rows
                )
            ):
                raise RuntimeError(
                    f"formal seed {seed} {comparison} per-episode action rows are invalid"
                )
            identities = {
                str(row.get("paired_identity_sha256", "")) for row in rows
            }
            if len(identities) != expected_episode_count or "" in identities:
                raise RuntimeError(
                    f"formal seed {seed} {comparison} episode identities are invalid"
                )
            identity_sets.append(identities)
            compared = differences = length_difference = changed = 0
            for row in rows:
                local_compared = int(row["aligned_steps_compared"])
                local_differences = int(row["aligned_action_differences"])
                local_length_difference = int(row["trace_length_difference"])
                pair_count = sum(
                    int(value)
                    for value in row["differing_action_pair_counts"].values()
                )
                if (
                    min(
                        local_compared,
                        local_differences,
                        local_length_difference,
                        int(row["left_trace_length"]),
                        int(row["right_trace_length"]),
                    )
                    < 0
                    or local_differences > local_compared
                    or pair_count != local_differences
                    or abs(
                        float(row["aligned_action_difference_rate"])
                        - local_differences / max(local_compared, 1)
                    )
                    > 1.0e-12
                    or bool(row["any_action_or_length_difference"])
                    != bool(local_differences or local_length_difference)
                    or row["left_action_field"] != aggregate["left_action_field"]
                    or row["right_action_field"] != aggregate["right_action_field"]
                ):
                    raise RuntimeError(
                        f"formal seed {seed} {comparison} per-episode action row drifted"
                    )
                compared += local_compared
                differences += local_differences
                length_difference += local_length_difference
                changed += int(bool(local_differences or local_length_difference))
            if (
                changed
                != int(aggregate["paired_episodes_with_any_raw_action_difference"])
                or compared != int(aggregate["aligned_steps_compared"])
                or differences != int(aggregate["aligned_raw_action_differences"])
                or length_difference
                != int(aggregate["total_trace_length_difference"])
                or abs(
                    float(aggregate["paired_episode_difference_rate"])
                    - changed / expected_episode_count
                )
                > 1.0e-12
                or abs(
                    float(aggregate["aligned_raw_action_difference_rate"])
                    - differences / max(compared, 1)
                )
                > 1.0e-12
            ):
                raise RuntimeError(
                    f"formal seed {seed} {comparison} aggregate action diff mismatch"
                )
        if any(identities != identity_sets[0] for identities in identity_sets[1:]):
            raise RuntimeError(
                f"formal seed {seed} action comparisons use different episode identities"
            )

    failure_samples = summary.get("failure_samples_g3", {})
    if set(failure_samples) != expected_seed_keys:
        raise RuntimeError("formal G3 failure-sample evidence is incomplete")
    required_failure_fields = {
        "episode_id", "scene_id", "instruction", "ne", "os", "spl", "ndtw",
        "sdtw", "steps", "collisions", "video_path",
    }
    for seed, rows in failure_samples.items():
        if not isinstance(rows, list) or any(
            not isinstance(row, Mapping)
            or not required_failure_fields.issubset(row)
            for row in rows
        ):
            raise RuntimeError(f"formal seed {seed} failure-sample contract is invalid")

    expected_source_labels = {"g0", "g1"} | {
        f"seed{seed}_{group}"
        for seed in SEEDS
        for group in ("g2", "g3")
    }
    source_jsonl = summary.get("source_jsonl", {})
    if set(source_jsonl) != expected_source_labels or any(
        not isinstance(paths, list) or len(paths) != expected_logical_shards
        for paths in source_jsonl.values()
    ):
        raise RuntimeError("formal source JSONL does not cover all 8 six-shard trials")

    mean_metrics = summary["arithmetic_mean_metrics"]
    positive_seeds = [
        seed
        for seed in SEEDS
        if float(per_seed[str(seed)]["g3"]["sr"])
        > float(per_seed[str(seed)]["g0"]["sr"])
        or float(per_seed[str(seed)]["g3"]["spl"])
        > float(per_seed[str(seed)]["g0"]["spl"])
    ]
    expected_gates = {
        "mean_sr_at_least_plus_1pp": (
            float(mean_metrics["g3"]["sr"])
            - float(mean_metrics["g0"]["sr"])
            >= 0.01
        ),
        "mean_spl_not_lower": (
            float(mean_metrics["g3"]["spl"])
            >= float(mean_metrics["g0"]["spl"])
        ),
        "at_least_two_of_three_positive_sr_or_spl": len(positive_seeds) >= 2,
        "mean_ne_not_worse": (
            float(mean_metrics["g3"]["ne"])
            <= float(mean_metrics["g0"]["ne"])
        ),
        "strict_full_pairing": True,
        "all_formal_videos_nonempty": True,
    }
    if summary.get("acceptance_gates") != expected_gates:
        raise RuntimeError("formal acceptance gates do not match the reported metrics")
    if summary.get("positive_seeds_sr_or_spl") != positive_seeds:
        raise RuntimeError("formal positive-seed accounting is inconsistent")
    expected_status = "accepted" if all(expected_gates.values()) else "needs_optimization"
    if summary.get("status") != expected_status:
        raise RuntimeError("formal decision does not match the predeclared acceptance gates")
    return {
        "seed_count": len(per_seed),
        "group_count_per_seed": len(FORMAL_GROUPS),
        "metric_count": len(FORMAL_METRICS),
        "effect_count": len(FORMAL_EFFECTS),
        "per_episode_action_diff_rows": (
            len(SEEDS) * len(FORMAL_ACTION_DIFFERENCES) * expected_episode_count
        ),
        "source_trial_count": len(source_jsonl),
        "logical_shards_per_trial": expected_logical_shards,
        "decision": expected_status,
    }


def verify_formal(
    root: Path, *, expected_gpu_ids: list[int], expected_logical_shards: int
) -> dict[str, Any]:
    formal_root = root / "runtime/correctnav/formal_20260811"
    status_root = root / "runtime/correctnav/status/formal_20260811"
    frozen_path = formal_root / "correctnav_fis_frozen_config.json"
    frozen = load_json(frozen_path)
    frozen_record = file_record(frozen_path)
    if (
        frozen.get("status") != "frozen"
        or frozen.get("selection_split") != "val_seen"
        or frozen.get("val_unseen_used_for_selection") is not False
        or int(frozen.get("settings", {}).get("evaluation_seed", -1)) != 42
        or set(frozen.get("formal_groups", {})) != {"G0", "G1", "G2", "G3"}
        or set(frozen.get("checkpoints", {})) != {"42", "123", "777"}
    ):
        raise RuntimeError("formal frozen configuration audit failed")
    frozen_sha = frozen_record["sha256"]
    supplemental_record = frozen.get("supplemental_a0_a7_val_seen")
    if not isinstance(supplemental_record, Mapping):
        raise RuntimeError("frozen configuration has no A0-A7 val_seen audit")
    supplemental_path = Path(str(supplemental_record.get("path", "")))
    file_record(supplemental_path, supplemental_record)
    supplemental = load_json(supplemental_path)
    selected_round = int(frozen.get("flywheel_round", -1))
    scheduler_name = str(frozen.get("settings", {}).get("name") or "")
    if scheduler_name.startswith("sft_"):
        scheduler_name = scheduler_name[len("sft_") :]
    expected_a0_a7_contracts = expected_protocol_contracts(
        selected_round=selected_round, scheduler_name=scheduler_name,
        selected_settings=supplemental.get("selected_settings", {}),
    )
    if (
        supplemental.get("status") != "complete"
        or supplemental.get("split") != "val_seen"
        or supplemental.get("val_unseen_loaded") is not False
        or supplemental.get("strictly_paired") is not True
        or int(supplemental.get("episode_count_per_trial", -1)) != 778
        or supplemental.get("definitions") != A0_A7_DEFINITIONS
        or int(supplemental.get("selected_flywheel_round", -1))
        != selected_round
        or supplemental.get("selected_scheduler_name") != scheduler_name
        or supplemental.get("selected_settings")
        != {
            "slow_interval": int(frozen["settings"]["slow_interval"]),
            "confidence_threshold": float(
                frozen["settings"]["confidence_threshold"]
            ),
            "max_point_age": int(frozen["settings"]["max_point_age"]),
            "safety_margin_m": float(frozen["settings"]["safety_margin_m"]),
        }
        or supplemental.get("protocol_contracts")
        != expected_a0_a7_contracts
        or set(supplemental.get("evaluation_protocol_audits", {}))
        != {f"A{index}" for index in range(8)}
        or any(
            set(seed_audits) != {"42", "123", "777"}
            or any(audit.get("status") != "passed" for audit in seed_audits.values())
            for seed_audits in supplemental.get(
                "evaluation_protocol_audits", {}
            ).values()
        )
    ):
        raise RuntimeError("A0-A7 val_seen audit changed after freeze")
    panel_id = f"correctnav_fis_val_unseen_{frozen_sha[:16]}"
    panel_status_path = status_root / "formal_panel" / f"{panel_id}.json"
    panel_status, panel_record = complete_json(panel_status_path)
    if (
        panel_status.get("frozen_config_sha256") != frozen_sha
        or panel_status.get("split") != "val_unseen"
        or panel_status.get("selection_split") != "val_seen"
        or panel_status.get("one_shot_no_seed_or_group_reruns") is not True
        or panel_status.get("gpu_ids") != expected_gpu_ids
        or panel_status.get("gpu_pool_source")
        != "experiment_controller_recorded_gpu_ids"
        or panel_status.get("gpu_pool_matches_experiment_controller") is not True
        or int(panel_status.get("logical_shards", -1)) != expected_logical_shards
    ):
        raise RuntimeError("formal panel status audit failed")
    panel_root = formal_root / panel_id
    summary_path = panel_root / "formal_summary.json"
    summary = load_json(summary_path)
    summary_contract = verify_formal_summary_contract(
        summary, expected_logical_shards=expected_logical_shards
    )
    if (
        summary.get("schema") != "nav3r-correctnav-fis-multiseed-formal-summary/v1"
        or summary.get("status") not in {"accepted", "needs_optimization"}
        or summary.get("strictly_paired") is not True
        or int(summary.get("episode_count_per_group", -1)) != EXPECTED_FORMAL_EPISODES
        or summary.get("seeds") != [42, 123, 777]
        or int(summary.get("evaluation_seed", -1)) != 42
        or summary.get("acceptance_gates", {}).get("strict_full_pairing") is not True
        or summary.get("acceptance_gates", {}).get("all_formal_videos_nonempty") is not True
        or set(summary.get("per_seed_metrics", {})) != {"42", "123", "777"}
        or set(summary.get("failure_samples_g3", {})) != {"42", "123", "777"}
        or set(summary.get("inference_repeatability", {}))
        != {
            "g0", "g1", "seed42_g2", "seed42_g3", "seed123_g2",
            "seed123_g3", "seed777_g2", "seed777_g3",
        }
        or any(
            item.get("status") != "passed"
            for item in summary.get("inference_repeatability", {}).values()
        )
        or set(summary.get("evaluation_protocol_attestation", {}))
        != {
            "g0", "g1", "seed42_g2", "seed42_g3", "seed123_g2",
            "seed123_g3", "seed777_g2", "seed777_g3",
        }
        or any(
            item.get("status") != "passed"
            or item.get("split") != "val_unseen"
            or int(item.get("num_shards", -1)) != expected_logical_shards
            or item.get("prediction_horizon") != 4
            or item.get("execution_chunk") != 1
            or item.get("max_history_frames") != 8
            or item.get("history_sampling_profile") != "rolling_recent"
            or item.get("max_reconstruction_frames") != 8
            or item.get("max_steps") != 162
            or item.get("success_distance_m") != 3.0
            or item.get("sensor_size") != 384
            or item.get("rgb_hfov_deg") != 120.0
            or item.get("max_new_tokens") != 128
            or item.get("prompt_profile") != "paired_fis"
            or item.get("rgb_preprocess_profile") != "habitat_rgb_native"
            or item.get("semantic_pixel_dtype") != "torch.bfloat16"
            or item.get("generation_cuda_autocast") is not False
            or item.get("attention_implementation") != "sdpa"
            or item.get("official_reference_attention_implementation") is not None
            or item.get("attention_backend_deviation_reason") is not None
            or item.get("action_decoder")
            != (
                "fis_fast_action_head"
                if str(item.get("policy_mode", "")).startswith("fis_")
                else "correctnav_autoregressive_text"
            )
            or item.get("action_parser_profile")
            != (
                "fis_fast_action_head_argmax"
                if str(item.get("policy_mode", "")).startswith("fis_")
                else "nav3r_global_regex_limit_prediction_horizon"
            )
            or item.get("effective_max_new_tokens")
            != (
                None
                if str(item.get("policy_mode", "")).startswith("fis_")
                else 128
            )
            or item.get("repeatability_max_abs_logit_drift") != 1.0e-5
            for item in summary.get(
                "evaluation_protocol_attestation", {}
            ).values()
        )
        or set(summary.get("policy_runtime_profile", {}))
        != {
            "g0", "g1", "seed42_g2", "seed42_g3", "seed123_g2",
            "seed123_g3", "seed777_g2", "seed777_g3",
        }
        or any(
            item.get("status") != "passed"
            or int(item.get("trace_count", 0)) <= 0
            or item.get("prompt_profile") != "paired_fis"
            or item.get("pixel_values_dtype") != "torch.bfloat16"
            or item.get("generation_cuda_autocast") is not False
            or item.get("action_decoder")
            != (
                "fis_fast_action_head"
                if "_g2" in label or "_g3" in label
                else "correctnav_autoregressive_text"
            )
            or item.get("action_parser_profile")
            != (
                "fis_fast_action_head_argmax"
                if "_g2" in label or "_g3" in label
                else "nav3r_global_regex_limit_prediction_horizon"
            )
            or item.get("effective_max_new_tokens")
            != (None if "_g2" in label or "_g3" in label else 128)
            or item.get("history_sampling_profile") != "rolling_recent"
            or item.get("max_history_frames") != 8
            or item.get("attention_implementation") != "sdpa"
            for label, item in summary.get("policy_runtime_profile", {}).items()
        )
        or set(summary.get("shared_correctnav_rgb_runtime_alignment", {}))
        != {
            "g0", "g1", "seed42_g2", "seed42_g3", "seed123_g2",
            "seed123_g3", "seed777_g2", "seed777_g3",
        }
        or any(
            item.get("status") != "passed"
            or item.get("vision_dtype") != "torch.bfloat16"
            or item.get("input_dtype") != "torch.bfloat16"
            for item in summary.get(
                "shared_correctnav_rgb_runtime_alignment", {}
            ).values()
        )
        or set(summary.get("fis_peft_rgb_runtime_alignment", {}))
        != {
            "seed42_g2", "seed42_g3", "seed123_g2", "seed123_g3",
            "seed777_g2", "seed777_g3",
        }
        or any(
            item.get("status") != "passed"
            or item.get("vision_dtype") != "torch.bfloat16"
            or item.get("input_dtype") != "torch.bfloat16"
            for item in summary.get("fis_peft_rgb_runtime_alignment", {}).values()
        )
    ):
        raise RuntimeError("formal multiseed summary audit failed")
    delivery_path = panel_root / "lightweight_delivery_manifest.json"
    delivery = load_json(delivery_path)
    delivery_evidence = verify_delivery_manifest(delivery)
    if delivery.get("formal_decision") != summary["status"]:
        raise RuntimeError("delivery decision differs from formal summary")
    return {
        "frozen_config": frozen_record,
        "panel_status": panel_record,
        "formal_summary": file_record(summary_path),
        "formal_metrics_csv": file_record(panel_root / "formal_metrics.csv"),
        "formal_report_markdown": file_record(panel_root / "formal_report.md"),
        "lightweight_delivery_manifest": file_record(delivery_path),
        "formal_decision": summary["status"],
        "formal_summary_contract": summary_contract,
        "supplemental_a0_a7_val_seen": file_record(supplemental_path),
        "performance_claim_permitted": summary["status"] == "accepted",
        **delivery_evidence,
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def verify_fastdtw_compatibility(root: Path) -> dict[str, Any]:
    audit_path = (
        root
        / "runtime/correctnav/status/formal_20260811/"
        "correctnav_fis_fastdtw_compat_audit.json"
    )
    audit, record = complete_json(
        audit_path, "nav3r-correctnav-fis-fastdtw-compat-audit/v1"
    )
    source_archive = Path(str(audit.get("source_archive", "")))
    installation = audit.get("isolated_installation")
    if not isinstance(installation, Mapping):
        raise RuntimeError("FastDTW isolated installation audit is missing")
    installed_root = Path(str(installation.get("root", "")))
    expected = {
        "backend": VLNCE_NDTW_BACKEND,
        "fastdtw_version": VLNCE_FASTDTW_VERSION,
        "fastdtw_radius": VLNCE_FASTDTW_RADIUS,
        "distance": "euclidean_l2_float64",
        "source_archive_sha256": VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
        "comparison_case_count": 100,
        "maximum_absolute_drift": 0.0,
        "tolerance": 1.0e-12,
    }
    mismatch = {
        key: {"expected": value, "recorded": audit.get(key)}
        for key, value in expected.items()
        if audit.get(key) != value
    }
    if (
        not source_archive.is_file()
        or file_sha(source_archive) != VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256
    ):
        mismatch["source_archive"] = {
            "expected": VLNCE_FASTDTW_SOURCE_ARCHIVE_SHA256,
            "recorded": (
                file_sha(source_archive) if source_archive.is_file() else None
            ),
        }
    recomputed_installation = static_tree_record(installed_root)
    if recomputed_installation != installation:
        mismatch["isolated_installation"] = {
            "expected": recomputed_installation,
            "recorded": installation,
        }
    comparisons = audit.get("comparisons")
    if not isinstance(comparisons, list) or len(comparisons) != 100:
        mismatch["comparisons"] = {
            "expected": "100 provenance rows",
            "recorded": len(comparisons) if isinstance(comparisons, list) else None,
        }
    if mismatch:
        raise RuntimeError(f"FastDTW compatibility audit failed: {mismatch}")
    return {"audit": record, **expected}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.project_root.resolve()
    preparation_path = root / "runtime/correctnav/status/correctnav_fis_preparation_manifest.json"
    preparation = load_json(preparation_path)
    preparation_record = file_record(preparation_path)
    if preparation.get("status") != "complete" or preparation_record["sha256"] != PREPARATION_SHA256:
        raise RuntimeError("preparation manifest audit failed")
    experiment_status, experiment_record = complete_json(
        root / "runtime/correctnav/status/formal_20260811/correctnav_fis_experiment_pipeline.json",
        "nav3r-correctnav-fis-experiment-pipeline-status/v1",
    )
    if (
        experiment_status.get("gradient_split") != "train"
        or experiment_status.get("selection_split") != "val_seen"
        or experiment_status.get("formal_split") != "val_unseen"
        or experiment_status.get("val_unseen_retuning_forbidden") is not True
        or experiment_status.get("external_process_interference") is not False
    ):
        raise RuntimeError("experiment pipeline boundary audit failed")
    experiment_gpu_ids = experiment_status.get("gpu_ids")
    if (
        not isinstance(experiment_gpu_ids, list)
        or not 3 <= len(experiment_gpu_ids) <= 8
        or len(set(experiment_gpu_ids)) != len(experiment_gpu_ids)
        or any(not isinstance(value, int) or not 0 <= value <= 7 for value in experiment_gpu_ids)
        or int(experiment_status.get("logical_shards", -1)) != 6
    ):
        raise RuntimeError("experiment pipeline GPU/shard audit failed")

    final_selection_path = root / "runtime/correctnav/val_seen_selection/final_selection.json"
    final_selection = load_json(final_selection_path)
    selection_evidence = verify_baseline_and_selection(root)
    payload = {
        "schema": "nav3r-correctnav-fis-final-completion-audit/v1",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "preparation_manifest": preparation_record,
        "requirements": {
            "vlnce_fastdtw_0_3_4_metric_compatibility": (
                verify_fastdtw_compatibility(root)
            ),
            "fixed_environment_recovery": selection_evidence[
                "environment_recovery"
            ],
            "full_train_and_val_seen_multimodal_cache": verify_cache(root),
            "same_protocol_rgb_only_baseline": selection_evidence["baselines"],
            "projector_three_seed_lora_and_train_only_flywheel": verify_training_and_flywheel(
                root, final_selection
            ),
            "val_seen_only_selection": selection_evidence["selections"],
            "frozen_one_shot_val_unseen_g0_g1_g2_g3": verify_formal(
                root,
                expected_gpu_ids=experiment_gpu_ids,
                expected_logical_shards=int(experiment_status["logical_shards"]),
            ),
            "experiment_pipeline": experiment_record,
        },
        "data_models_caches_videos_remote_only": True,
        "local_sync_allowlist": ["code", "JSON", "CSV", "Markdown", "manifests"],
    }
    output = args.output.resolve()
    if output.exists():
        existing = load_json(output)
        left = dict(existing)
        right = dict(payload)
        left.pop("created_at", None)
        right.pop("created_at", None)
        if left != right:
            raise FileExistsError(f"completion audit exists with different evidence: {output}")
        print(json.dumps(existing, ensure_ascii=False, indent=2))
        return
    atomic_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
