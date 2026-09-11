#!/usr/bin/env python3
"""Freeze a lightweight, auditable handoff manifest for the FIS experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"expected a JSON object: {path}")
    return payload


def require_complete(path: Path) -> dict[str, Any]:
    payload = read_json(path)
    if payload.get("status") != "complete":
        raise RuntimeError(f"required preparation artifact is not complete: {path}")
    return payload


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--remote-test-result", type=Path, required=True)
    parser.add_argument(
        "--allow-incomplete",
        action="store_true",
        help="write a blocked handoff manifest instead of failing when GPU smoke gates are pending",
    )
    args = parser.parse_args()
    root = args.root.resolve()
    status = root / "runtime/correctnav/status"

    required_status = {
        "data": status / "correctnav_required_data_manifest.json",
        "model_assets": status / "correctnav_model_assets_manifest.json",
        "siglip": status / "correctnav_siglip_manifest.json",
        "habitat": status / "correctnav_habitat_lab_setup.json",
        "python_environment": status / "correctnav_fis_python_setup.json",
        "cache_index": root / "runtime/correctnav/fis_cache/index/manifest.json",
        "rgbd_pose_smoke": status / "correctnav_fis_cache_smoke_result.json",
        "rgb_model_smoke_status": status / "correctnav_rgb_smoke_val_seen.json",
        "remote_tests": args.remote_test_result,
    }
    artifacts: dict[str, dict[str, Any]] = {}
    pending_gates: list[str] = []
    for name, path in required_status.items():
        if not path.is_file():
            artifacts[name] = {"status": "missing"}
            pending_gates.append(name)
            continue
        artifacts[name] = read_json(path)
        if artifacts[name].get("status") != "complete":
            pending_gates.append(name)
    if pending_gates and not args.allow_incomplete:
        raise RuntimeError(f"preparation gates are not complete: {pending_gates}")
    if artifacts["cache_index"].get("identity_overlap_count") != 0:
        raise RuntimeError("cache index split identities overlap")
    if artifacts["rgbd_pose_smoke"].get("status") == "complete" and int(
        artifacts["rgbd_pose_smoke"].get("requested_episode_count", 0)
    ) < 1:
        raise RuntimeError("RGB-D/pose cache smoke contains no episode")
    if artifacts["remote_tests"].get("status") == "complete" and int(
        artifacts["remote_tests"].get("passed", 0)
    ) < 1:
        raise RuntimeError("remote code test report contains no passing test")
    rgb_smoke_summary_path = (
        root
        / "runtime/correctnav/fis_smoke/correctnav_rgb_smoke_val_seen/episode_metrics.summary.json"
    )
    rgb_smoke_summary = read_json(rgb_smoke_summary_path) if rgb_smoke_summary_path.is_file() else {"status": "missing"}
    if artifacts["rgb_model_smoke_status"].get("status") == "complete" and int(
        rgb_smoke_summary.get("metrics", {}).get("episodes_complete", 0)
    ) < 1:
        raise RuntimeError("CorrectNav RGB model smoke contains no complete episode")

    code_paths = [
        "nav3r_fis/model/multimodal_projectors.py",
        "nav3r_fis/model/slow_memory.py",
        "nav3r_fis/model/fast_policy.py",
        "nav3r_fis/model/correctnav_fis.py",
        "nav3r_fis/model/training_wrapper.py",
        "nav3r_fis/data/multimodal_collator.py",
        "nav3r/navigation/correctnav_policy.py",
        "nav3r/navigation/r2r_closed_loop.py",
        "scripts/build_r2r_fis_cache_index.py",
        "scripts/audit_correctnav_fis_inputs.py",
        "scripts/collect_r2r_fis_rgbd_cache.py",
        "scripts/run_correctnav_fis_cache_smoke_h800.sh",
        "scripts/train_correctnav_fis_lora.py",
        "scripts/run_correctnav_fis_lora_seed_h800.sh",
        "scripts/eval_correctnav_r2r_single_gpu.py",
        "scripts/run_correctnav_r2r_smoke_h800.sh",
        "scripts/summarize_correctnav_fis_ablation.py",
        "scripts/finalize_correctnav_fis_preparation.py",
        "scripts/run_correctnav_fis_python_setup.sh",
        "scripts/run_correctnav_model_assets_download.sh",
        "scripts/install_mp3d_scene_dataset_config.sh",
        "scripts/download_correctnav_siglip_remote.py",
        "scripts/run_correctnav_siglip_download.sh",
        "configs/correctnav_fis_r2r.yaml",
        "tests/test_correctnav_fis.py",
        "tests/test_r2r_fis_cache_index.py",
        "tests/test_training_wrapper.py",
        "tests/test_correctnav_fis_ablation.py",
        "nav3r/tests/test_r2r_closed_loop.py",
    ]
    missing_code = [name for name in code_paths if not (root / name).is_file()]
    if missing_code:
        raise FileNotFoundError(f"missing handoff code: {missing_code}")

    preparation_complete = not pending_gates
    payload = {
        "schema": "nav3r-correctnav-fis-preparation-manifest/v1",
        "status": "complete" if preparation_complete else "blocked",
        "readiness": (
            "ready_for_feature_materialization_and_formal_training"
            if preparation_complete
            else "blocked_by_pending_preparation_gates"
        ),
        "pending_gates": pending_gates,
        "not_a_formal_result": True,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "project_root": str(root),
        "sources": {
            "CorrectNav": {
                "path": str(root / "third_party/CorrectNav"),
                "commit": artifacts["data"]["correctnav_code"]["git_sha"],
            },
            "VLN-CE": {
                "path": str(root / "third_party/VLN-CE"),
                "commit": artifacts["data"]["vlnce_code"]["git_sha"],
            },
            "Habitat-Lab": {
                "path": str(root / "runtime/correctnav/dependencies/habitat-lab"),
                "commit": artifacts["habitat"]["commit"],
            },
        },
        "artifacts": {
            name: {
                "path": str(path.resolve()),
                "sha256": sha256(path) if path.is_file() else None,
                "payload": artifacts[name],
            }
            for name, path in required_status.items()
        },
        "extra_assets": {
            "mp3d_scene_dataset_config": {
                "path": str(
                    (
                        root
                        / "runtime/correctnav/data/habitat-data-0.2.5/scenes/mp3d/mp3d.scene_dataset_config.json"
                    ).resolve()
                ),
                "sha256": sha256(
                    root
                    / "runtime/correctnav/data/habitat-data-0.2.5/scenes/mp3d/mp3d.scene_dataset_config.json"
                ),
                "source": "https://dl.fbaipublicfiles.com/habitat/mp3d/config_v1/mp3d.scene_dataset_config.json",
            }
        },
        "rgb_model_smoke_summary": {
            "path": str(rgb_smoke_summary_path.resolve()),
            "sha256": sha256(rgb_smoke_summary_path) if rgb_smoke_summary_path.is_file() else None,
            "payload": rgb_smoke_summary,
        },
        "code": [
            {"path": str((root / name).resolve()), "sha256": sha256(root / name)}
            for name in code_paths
        ],
        "experiment_boundaries": {
            "completed": [
                "MP3D and R2R split integrity audit",
                "CorrectNav, SigLIP and Gibson-only DD-PPO weight pinning",
                "Habitat-Lab/Baselines and minimal public FIS environment verification",
                "leakage-free train/val_seen/val_unseen cache index",
                "real Habitat RGB-D/pose trajectory cache smoke",
                "real CorrectNav RGB R2R val_seen model-load/inference/video smoke",
                "CPU mechanical tests for projectors, memory, scheduler, collator and video writer",
            ],
            "not_completed": [
                "full R2R train depth/PTv3/zplusm feature materialization",
                "CorrectNav RGB-only same-protocol baseline reproduction",
                "three-seed Fast-in-Slow LoRA training and flywheel",
                "paired val_seen and one-shot val_unseen video evaluation",
                "official performance claim for the new Fast-in-Slow system",
            ],
        },
        "formal_split_policy": {
            "train": "gradient updates and train-only flywheel",
            "val_seen": "checkpoint, scheduler and geometry-gate selection",
            "val_unseen": "single frozen formal report; no tuning",
        },
        "mandatory_geometry_ablation": [
            "G0 RGB-only without safety gate",
            "G1 RGB-only with safety gate",
            "G2 full Fast-in-Slow without safety gate",
            "G3 full Fast-in-Slow with safety gate",
        ],
    }
    atomic_json(args.output, payload)
    print(json.dumps({"status": payload["status"], "readiness": payload["readiness"], "output": str(args.output)}, indent=2))


if __name__ == "__main__":
    main()
