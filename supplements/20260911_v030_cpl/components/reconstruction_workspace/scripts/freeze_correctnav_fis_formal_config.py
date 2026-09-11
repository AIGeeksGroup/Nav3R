#!/usr/bin/env python3
"""Freeze the val_seen-selected settings before any val_unseen process starts."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.summarize_correctnav_fis_a0_a7_val_seen import (
    DEFINITIONS as A0_A7_DEFINITIONS,
    expected_protocol_contracts,
)
from scripts.select_correctnav_fis_val_seen import (
    validate_selection_ranking,
    validate_selection_source_replay,
)


PREPARATION_MANIFEST_SHA256 = (
    "af0370622979b2d81d81ab5df12bc6e514e084c11a52f982b7ce569668292f9d"
)
SOURCE_FILES = (
    "configs/correctnav_fis_val_seen_candidates.json",
    "scripts/verify_correctnav_fis_formal_assets.py",
    "scripts/freeze_correctnav_fis_formal_config.py",
    "scripts/collect_r2r_fis_rgbd_cache.py",
    "scripts/build_r2r_fis_cache_index.py",
    "scripts/materialize_correctnav_fis_depth_features.py",
    "scripts/materialize_correctnav_fis_point_features.py",
    "scripts/validate_correctnav_fis_cache_stage.py",
    "scripts/build_correctnav_fis_training_samples.py",
    "scripts/run_correctnav_fis_cache_pipeline_h800.sh",
    "scripts/run_correctnav_fis_rgbd_materialization_h800.sh",
    "scripts/run_correctnav_fis_depth_materialization_h800.sh",
    "scripts/run_correctnav_fis_point_materialization_h800.sh",
    "scripts/train_correctnav_fis_lora.py",
    "scripts/run_correctnav_fis_lora_seed_h800.sh",
    "scripts/collect_correctnav_fis_flywheel.py",
    "scripts/build_correctnav_fis_flywheel_index.py",
    "scripts/run_correctnav_fis_flywheel_h800.sh",
    "scripts/run_correctnav_fis_experiment_pipeline_h800.sh",
    "scripts/systemd/nav3r-correctnav-fis-cache-resume.service",
    "scripts/systemd/nav3r-correctnav-fis-experiment.service",
    "scripts/build_correctnav_fis_val_seen_specs.py",
    "scripts/summarize_correctnav_fis_eval_group.py",
    "scripts/select_correctnav_fis_gate_val_seen.py",
    "scripts/select_correctnav_fis_val_seen.py",
    "scripts/eval_correctnav_r2r_single_gpu.py",
    "scripts/run_correctnav_fis_eval_h800.sh",
    "scripts/run_correctnav_fis_formal_panel_h800.sh",
    "scripts/summarize_correctnav_fis_multiseed.py",
    "scripts/summarize_correctnav_fis_a0_a7_val_seen.py",
    "scripts/build_correctnav_fis_formal_report.py",
    "scripts/audit_correctnav_fis_completion.py",
    "scripts/audit_correctnav_fis_fastdtw_compat.py",
    "scripts/audit_correctnav_fis_environment_recovery.py",
    "scripts/audit_correctnav_fis_partial_eval.py",
    "scripts/archive_correctnav_fis_invalid_ndtw_evidence.py",
    "scripts/sync_correctnav_fis_lightweight_results.ps1",
    "scripts/correctnav_fis_point_worker.py",
    "nav3r/navigation/r2r_closed_loop.py",
    "nav3r/navigation/correctnav_policy.py",
    "nav3r/navigation/correctnav_fis_policy.py",
    "nav3r/navigation/zplusm_geometry.py",
    "nav3r/integration/navr1_bridge.py",
    "nav3r/integration/correctnav_bridge.py",
    "nav3r/integration/ptv3_bridge.py",
    "nav3r/integration/ptv3_token_encoder.py",
    "nav3r/integration/sim3_alignment.py",
    "nav3r/integration/sonata_bridge.py",
    "nav3r/stream_session.py",
    "nav3r/visualization/utils.py",
    "nav3r_fis/depth_features.py",
    "nav3r_fis/point_validity.py",
    "nav3r_fis/data/__init__.py",
    "nav3r_fis/model/fast_policy.py",
    "nav3r_fis/model/training_wrapper.py",
    "nav3r_fis/model/__init__.py",
    "nav3r_fis/data/multimodal_collator.py",
    "nav3r_fis/model/correctnav_fis.py",
    "nav3r_fis/model/slow_memory.py",
    "nav3r_fis/model/multimodal_projectors.py",
)

FROZEN_PROTOCOL = {
    "evaluation_seed": 42,
    "prediction_horizon": 4,
    "max_history_frames": 8,
    "max_reconstruction_frames": 8,
    "max_steps": 162,
    "success_distance_m": 3.0,
    "sensor_size": 384,
    "rgb_hfov_deg": 120.0,
    "forward_step_m": 0.25,
    "turn_angle_deg": 30,
    "video_fps": 4,
    "execution_chunk": 1,
    "repeatability_max_abs_logit_drift": 1.0e-5,
}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def tree_sha(root: Path) -> str:
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    if not files:
        raise RuntimeError(f"checkpoint directory is empty: {root}")
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(bytes.fromhex(file_sha(path)))
    return digest.hexdigest()


def checkpoint_record(path: Path) -> dict[str, Any]:
    resolved = path.resolve()
    if resolved.is_file():
        return {
            "path": str(resolved),
            "kind": "file",
            "sha256": file_sha(resolved),
            "bytes": resolved.stat().st_size,
        }
    if resolved.is_dir():
        return {
            "path": str(resolved),
            "kind": "directory",
            "tree_sha256": tree_sha(resolved),
            "file_count": sum(path.is_file() for path in resolved.rglob("*")),
        }
    raise FileNotFoundError(resolved)


def require_record(record: Any) -> Path:
    if not isinstance(record, dict) or not record.get("path"):
        raise RuntimeError("training lineage contains no artifact record")
    path = Path(record["path"]).resolve()
    if checkpoint_record(path) != record:
        raise RuntimeError(f"training lineage artifact changed: {path}")
    return path


def verify_training_lineage(result_path: Path, expected_stage: str, seed: int) -> None:
    result_path = result_path.resolve()
    result = json.loads(result_path.read_text(encoding="utf-8"))
    gradient = result.get("gradient_audit", {})
    required_groups = set(gradient.get("required_groups", []))
    common_required_groups = {
        "rgb_projector", "depth_projector", "point_projector",
        "language_rgb_alignment_projector", "slow_memory_bridge",
        "previous_memory_gate", "goal_auxiliary_heads", "memory_boundary",
    }
    forbidden_groups = set(gradient.get("forbidden_groups", []))
    frozen = result.get("frozen_parameter_audit", {})
    vision = result.get("vision_tower_runtime_audit", {})
    if (
        result.get("status") != "complete"
        or result.get("stage") != expected_stage
        or int(result.get("seed", -1)) != seed
        or result.get("selection_split") != "val_seen"
        or result.get("val_unseen_loaded") is not False
        or result.get("answer_target_tokens_used_by_slow_or_fast_policy") is not False
        or result.get("recurrent_slow_memory_training") is not True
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
        raise RuntimeError(f"training lineage stage/seed mismatch: {result_path}")
    lineage = result.get("initialization_lineage")
    if not isinstance(lineage, dict):
        raise RuntimeError(f"training lineage is missing: {result_path}")
    if expected_stage == "projector_warmup":
        alignment = result.get("best_projector_alignment_audit", {})
        scope = result.get("stage_trainability", {})
        if (
            lineage != {"parent_stage": None, "artifacts": {}}
            or "fast_action_head" in required_groups
            or forbidden_groups != {"fast_action_head", "lora"}
            or scope.get("projector_warmup_action_head_frozen") is not True
            or alignment.get("status") != "passed"
            or int(alignment.get("sample_count", 0)) < 128
        ):
            raise RuntimeError(f"projector warmup has an unexpected parent: {result_path}")
        return
    lora_checkpoint = result.get("lora_checkpoint_audit", {})
    if (
        lora_checkpoint.get("status") != "passed"
        or int(lora_checkpoint.get("lora_tensor_count", 0)) <= 0
        or int(lora_checkpoint.get("rgb_projector_tensor_count", 0)) <= 0
        or lora_checkpoint.get(
            "learned_rgb_projector_deployed_via_peft_modules_to_save"
        )
        is not True
    ):
        raise RuntimeError(f"PEFT deployment audit failed: {result_path}")
    if not {"lora", "fast_action_head"}.issubset(required_groups):
        raise RuntimeError(f"SFT gradient scope is incomplete: {result_path}")
    parent_stage = "projector_warmup" if expected_stage == "lora_sft" else "lora_sft"
    parent_seed = 42 if expected_stage == "lora_sft" else seed
    if (
        lineage.get("parent_stage") != parent_stage
        or int(lineage.get("parent_seed", -1)) != parent_seed
    ):
        raise RuntimeError(f"training lineage parent mismatch: {result_path}")
    parent_result = require_record(lineage.get("parent_training_result"))
    parent_best = parent_result.parent / "best"
    artifacts = lineage.get("artifacts", {})
    expected_artifacts = (
        {
            "initial_adapter": parent_best / "fis_adapter.pt",
            "initial_rgb_projector": parent_best / "rgb_projector.pt",
        }
        if expected_stage == "lora_sft"
        else {
            "initial_adapter": parent_best / "fis_adapter.pt",
            "initial_lora": parent_best / "lora",
        }
    )
    if set(artifacts) != set(expected_artifacts):
        raise RuntimeError(f"training lineage artifact set mismatch: {result_path}")
    for name, expected_path in expected_artifacts.items():
        actual_path = require_record(artifacts[name])
        if actual_path != expected_path.resolve():
            raise RuntimeError(f"training lineage path mismatch for {name}: {result_path}")
    verify_training_lineage(parent_result, parent_stage, parent_seed)


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection-json", type=Path, required=True)
    parser.add_argument("--preparation-manifest", type=Path, required=True)
    parser.add_argument("--asset-audit", type=Path, required=True)
    parser.add_argument("--a0-a7-val-seen-summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(
            f"formal freeze is immutable and already exists: {args.output.resolve()}"
        )
    selection = json.loads(args.selection_json.read_text(encoding="utf-8"))
    if selection.get("status") != "complete":
        raise RuntimeError("val_seen selection is incomplete")
    if selection.get("selection_split") != "val_seen":
        raise RuntimeError("selection did not use val_seen")
    if selection.get("val_unseen_loaded") is not False:
        raise RuntimeError("selection record does not prove val_unseen isolation")
    ranking_audit = validate_selection_ranking(selection)
    replay_audit = validate_selection_source_replay(
        selection, expected_episodes=778
    )
    source_specification = selection.get("source_specification")
    if (
        selection.get("selection_kind") != "flywheel_round"
        or selection.get("selection_ranking_audit") != ranking_audit
        or selection.get("selection_source_replay_audit") != replay_audit
        or not isinstance(source_specification, dict)
    ):
        raise RuntimeError("final flywheel selection ranking proof failed")
    source_spec_path = Path(str(source_specification.get("path", ""))).resolve()
    if (
        not source_spec_path.is_file()
        or file_sha(source_spec_path) != source_specification.get("sha256")
    ):
        raise RuntimeError("final flywheel selection source specification changed")
    selected = selection["selected_candidate"]
    selected_settings = dict(selected["settings"])
    required_selected_settings = {
        "safety_margin_m",
        "slow_interval",
        "confidence_threshold",
        "max_point_age",
        "memory_tokens",
    }
    missing_settings = sorted(required_selected_settings - set(selected_settings))
    if missing_settings:
        raise RuntimeError(
            f"selected val_seen candidate omits frozen settings: {missing_settings}"
        )
    settings = {**FROZEN_PROTOCOL, **selected_settings}
    for key, value in FROZEN_PROTOCOL.items():
        if settings[key] != value:
            raise RuntimeError(
                f"val_seen candidate changed fixed protocol {key}: {settings[key]} != {value}"
            )

    preparation_manifest = args.preparation_manifest.resolve()
    preparation_sha = file_sha(preparation_manifest)
    if preparation_sha != PREPARATION_MANIFEST_SHA256:
        raise RuntimeError(
            "preparation manifest SHA256 mismatch: "
            f"{preparation_sha} != {PREPARATION_MANIFEST_SHA256}"
        )
    preparation_payload = json.loads(preparation_manifest.read_text(encoding="utf-8"))
    if preparation_payload.get("status") != "complete":
        raise RuntimeError("preparation manifest is not complete")
    asset_audit_path = args.asset_audit.resolve()
    asset_audit = json.loads(asset_audit_path.read_text(encoding="utf-8"))
    asset_snapshot = asset_audit.get("snapshot")
    required_asset_sections = {
        "preparation_manifest",
        "preparation_artifacts",
        "asset_manifests",
        "correctnav_model",
        "siglip",
        "ddppo_depth",
        "geometry_models",
        "data",
        "feature_lineage",
        "external_source",
        "fixed_expected_hashes",
    }
    if (
        asset_audit.get("status") != "complete"
        or asset_audit.get("comparison", {}).get("status") != "pre_freeze_snapshot"
        or not isinstance(asset_snapshot, dict)
        or canonical_sha(asset_snapshot) != asset_audit.get("snapshot_sha256")
        or asset_snapshot.get("preparation_manifest", {}).get("sha256")
        != preparation_sha
        or not required_asset_sections.issubset(asset_snapshot)
    ):
        raise RuntimeError("formal asset audit fails the immutable pre-freeze audit")
    supplemental_path = args.a0_a7_val_seen_summary.resolve()
    supplemental = json.loads(supplemental_path.read_text(encoding="utf-8"))
    selected_round = int(selected.get("flywheel_round", 0))
    scheduler_name = str(selected["settings"].get("name") or "")
    if scheduler_name.startswith("sft_"):
        scheduler_name = scheduler_name[len("sft_") :]
    expected_a0_a7_contracts = expected_protocol_contracts(
        selected_round=selected_round, scheduler_name=scheduler_name,
        selected_settings=supplemental.get("selected_settings", {}),
    )
    if (
        supplemental.get("status") != "complete"
        or supplemental.get("schema") != "nav3r-correctnav-fis-a0-a7-val-seen/v1"
        or supplemental.get("split") != "val_seen"
        or supplemental.get("val_unseen_loaded") is not False
        or supplemental.get("strictly_paired") is not True
        or int(supplemental.get("episode_count_per_trial", -1)) != 778
        or supplemental.get("seeds") != [42, 123, 777]
        or supplemental.get("definitions") != A0_A7_DEFINITIONS
        or int(supplemental.get("selected_flywheel_round", -1))
        != selected_round
        or supplemental.get("selected_scheduler_name") != scheduler_name
        or supplemental.get("selected_settings")
        != {
            "slow_interval": int(selected["settings"]["slow_interval"]),
            "confidence_threshold": float(
                selected["settings"]["confidence_threshold"]
            ),
            "max_point_age": int(selected["settings"]["max_point_age"]),
            "safety_margin_m": float(selected["settings"]["safety_margin_m"]),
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
        raise RuntimeError("A0-A7 val_seen supplemental ablation is incomplete")
    checkpoints = selected["checkpoints"]
    frozen_checkpoints: dict[str, Any] = {}
    for seed in (42, 123, 777):
        entry = checkpoints[str(seed)]
        training_result_path = Path(entry["fis_adapter"]).resolve().parent.parent / "result.json"
        training_result = json.loads(training_result_path.read_text(encoding="utf-8"))
        expected_stage = "flywheel_sft" if int(selected.get("flywheel_round", 0)) > 0 else "lora_sft"
        training_gradient = training_result.get("gradient_audit", {})
        training_required = set(training_gradient.get("required_groups", []))
        common_training_required = {
            "rgb_projector", "depth_projector", "point_projector",
            "language_rgb_alignment_projector", "slow_memory_bridge",
            "previous_memory_gate", "goal_auxiliary_heads", "memory_boundary",
        }
        frozen_audit = training_result.get("frozen_parameter_audit", {})
        vision_audit = training_result.get("vision_tower_runtime_audit", {})
        lora_checkpoint_audit = training_result.get("lora_checkpoint_audit", {})
        if (
            training_result.get("status") != "complete"
            or training_result.get("stage") != expected_stage
            or int(training_result.get("seed", -1)) != seed
            or training_result.get("selection_split") != "val_seen"
            or training_result.get("val_unseen_loaded") is not False
            or training_gradient.get("status") != "passed"
            or not {"lora", "fast_action_head"}.issubset(training_required)
            or not common_training_required.issubset(training_required)
            or training_result.get("recurrent_slow_memory_training") is not True
            or int(training_result.get("val_seen_samples", 0)) < 38154
            or int(training_result.get("checkpoint_val_seen_samples", 0)) != 778
            or int(training_result.get("checkpoint_val_seen_episode_count", 0)) != 778
            or training_result.get("answer_target_tokens_used_by_slow_or_fast_policy") is not False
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
            or lora_checkpoint_audit.get("status") != "passed"
            or int(lora_checkpoint_audit.get("lora_tensor_count", 0)) <= 0
            or int(
                lora_checkpoint_audit.get("rgb_projector_tensor_count", 0)
            )
            <= 0
            or lora_checkpoint_audit.get(
                "learned_rgb_projector_deployed_via_peft_modules_to_save"
            )
            is not True
        ):
            raise RuntimeError(
                f"seed {seed} training result fails the formal freeze audit: {training_result_path}"
            )
        verify_training_lineage(training_result_path, expected_stage, seed)
        frozen_checkpoints[str(seed)] = {
            "lora": checkpoint_record(Path(entry["lora"])),
            "fis_adapter": checkpoint_record(Path(entry["fis_adapter"])),
            "rgb_projector": checkpoint_record(Path(entry["rgb_projector"])),
            "training_result": checkpoint_record(training_result_path),
        }
    frozen_sources = {
        relative: checkpoint_record(REPO / relative)
        for relative in SOURCE_FILES
    }
    payload = {
        "schema": "nav3r-correctnav-fis-formal-freeze/v2",
        "status": "frozen",
        "selection_split": "val_seen",
        "val_unseen_used_for_selection": False,
        "selected_candidate_name": selected["name"],
        "flywheel_round": selected.get("flywheel_round", 0),
        "settings": settings,
        "checkpoints": frozen_checkpoints,
        "formal_groups": {
            "G0": {"policy_mode": "single1", "seed": 42, "learned_fusion": False, "geometry_gate": False},
            "G1": {"policy_mode": "single1_zplusm", "seed": 42, "learned_fusion": False, "geometry_gate": True},
            "G2": {"policy_mode": "fis_single1", "seeds": [42, 123, 777], "learned_fusion": True, "geometry_gate": False},
            "G3": {"policy_mode": "fis_single1_zplusm", "seeds": [42, 123, 777], "learned_fusion": True, "geometry_gate": True},
        },
        "preparation_manifest": {
            "path": str(preparation_manifest),
            "sha256": preparation_sha,
            "status": preparation_payload["status"],
        },
        "asset_audit": checkpoint_record(asset_audit_path),
        "asset_snapshot_sha256": asset_audit["snapshot_sha256"],
        "supplemental_a0_a7_val_seen": checkpoint_record(supplemental_path),
        "source_code": frozen_sources,
        "selection_json": {
            "path": str(args.selection_json.resolve()),
            "sha256": file_sha(args.selection_json),
        },
        "freeze_source_sha256": file_sha(Path(__file__)),
        "mutation_policy": "immutable after creation; any change requires a new val_seen selection and new formal root",
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
