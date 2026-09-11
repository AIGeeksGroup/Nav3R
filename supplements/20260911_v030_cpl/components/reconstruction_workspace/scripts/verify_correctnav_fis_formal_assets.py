#!/usr/bin/env python3
"""Recompute every immutable asset used by the frozen CorrectNav/FIS panel.

The first invocation creates the pre-freeze snapshot.  The formal-panel
invocation supplies that snapshot with ``--expected-audit`` and recomputes the
same records before any val_unseen environment is opened.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


REPO = Path(__file__).resolve().parents[1]
PREPARATION_SHA256 = (
    "af0370622979b2d81d81ab5df12bc6e514e084c11a52f982b7ce569668292f9d"
)
ZPLUSM_SHA256 = "68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1"
MVSPLAT_CHECKPOINT_SHA256 = (
    "83d0d9eaa753fa4a1f925288dc1f90b8c3297fad0ab0f6ed1f11a1c5946da25a"
)
MVSPLAT_CONFIG_SHA256 = (
    "0d527ab4f77c4c892ceca23341ec6cafebc1b8f51881812104e36a9eaa414f7d"
)
SONATA_SHA256 = "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
SONATA_COMMIT = "18c09ff8d713494f78a8213792262b910977a65d"
CORRECTNAV_COMMIT = "f719e7fd77dd115572b9829ff4d43956b9c75467"
VLNCE_COMMIT = "729d141b2ee10628061ada74dd3a5b9f70faeba5"
DEPTH_CHECKPOINT_SHA256 = (
    "f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a"
)
EXPECTED_SPLITS = {
    "train": (10819, 61),
    "val_seen": (778, 53),
    "val_unseen": (1839, 11),
    "test": (3408, 18),
}
EXPECTED_CACHE_EPISODES = {"train": 10819, "val_seen": 778}
EXPECTED_CACHE_FRAMES = {"train": 516503, "val_seen": 38154}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_file(path: Path) -> Path:
    resolved = path.resolve()
    if not resolved.is_file() or resolved.stat().st_size <= 0:
        raise FileNotFoundError(f"required nonempty file is missing: {resolved}")
    return resolved


def file_record(
    path: Path,
    *,
    expected_sha256: str | None = None,
    expected_bytes: int | None = None,
) -> dict[str, Any]:
    resolved = require_file(path)
    size = resolved.stat().st_size
    digest = file_sha(resolved)
    if expected_bytes is not None and size != int(expected_bytes):
        raise RuntimeError(f"byte mismatch for {resolved}: {size} != {expected_bytes}")
    if expected_sha256 is not None and digest != expected_sha256:
        raise RuntimeError(f"SHA256 mismatch for {resolved}: {digest} != {expected_sha256}")
    return {"path": str(resolved), "bytes": size, "sha256": digest}


def _tree_files(root: Path) -> list[Path]:
    excluded_parts = {".git", "__pycache__", ".pytest_cache"}
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file()
        and not any(part in excluded_parts for part in path.relative_to(root).parts)
        and path.suffix != ".pyc"
    )


def tree_record(root: Path) -> dict[str, Any]:
    resolved = root.resolve()
    if not resolved.is_dir():
        raise FileNotFoundError(f"required directory is missing: {resolved}")
    files = _tree_files(resolved)
    if not files:
        raise RuntimeError(f"required directory is empty: {resolved}")
    digest = hashlib.sha256()
    total_bytes = 0
    for path in files:
        relative = path.relative_to(resolved).as_posix()
        size = path.stat().st_size
        sha256 = file_sha(path)
        total_bytes += size
        digest.update(f"{relative}\0{size}\0{sha256}\n".encode("utf-8"))
    return {
        "path": str(resolved),
        "file_count": len(files),
        "total_bytes": total_bytes,
        "tree_sha256": digest.hexdigest(),
        "exclusions": [".git", "__pycache__", ".pytest_cache", "*.pyc"],
    }


def json_payload(path: Path) -> dict[str, Any]:
    payload = json.loads(require_file(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RuntimeError(f"JSON object required: {path.resolve()}")
    return payload


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def git_record(root: Path, expected_commit: str) -> dict[str, Any]:
    resolved = root.resolve()
    if not (resolved / ".git").exists():
        raise RuntimeError(f"Git metadata is required for {resolved}")
    commit = subprocess.run(
        ["git", "-C", str(resolved), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if commit != expected_commit:
        raise RuntimeError(f"Git commit mismatch for {resolved}: {commit} != {expected_commit}")
    status = subprocess.run(
        ["git", "-C", str(resolved), "status", "--porcelain", "--untracked-files=all"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    if status:
        raise RuntimeError(f"Git worktree is not clean: {resolved}\n{status}")
    return {"path": str(resolved), "commit": commit, "clean": True}


def declared_source_tree_record(
    root: Path, *, declared_commit: str, expected_commit: str
) -> dict[str, Any]:
    if declared_commit != expected_commit:
        raise RuntimeError(
            f"declared source commit mismatch: {declared_commit} != {expected_commit}"
        )
    return {
        "declared_base_commit": declared_commit,
        "declared_base_commit_matches_fixed_preparation": True,
        "deployed_tree": tree_record(root),
    }


def resolve_manifest(
    override: Path | None, preparation: dict[str, Any], artifact_name: str
) -> Path:
    frozen_path = Path(preparation["artifacts"][artifact_name]["path"]).resolve()
    if override is not None and override.resolve() != frozen_path:
        raise RuntimeError(
            f"{artifact_name} manifest override differs from preparation manifest: "
            f"{override.resolve()} != {frozen_path}"
        )
    return frozen_path


def verify_child_manifest(
    path: Path, preparation: dict[str, Any], artifact_name: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    expected = preparation["artifacts"][artifact_name]
    record = file_record(path, expected_sha256=expected["sha256"])
    payload = json_payload(path)
    if payload != expected["payload"]:
        raise RuntimeError(
            f"{artifact_name} manifest payload differs from the signed preparation manifest"
        )
    if payload.get("status") != "complete":
        raise RuntimeError(f"{artifact_name} manifest is not complete")
    return record, payload


def verify_all_preparation_artifacts(
    preparation: dict[str, Any],
) -> dict[str, Any]:
    records: dict[str, Any] = {}
    for name, expected in sorted(preparation["artifacts"].items()):
        path = Path(expected["path"])
        record = file_record(path, expected_sha256=expected["sha256"])
        actual_payload = json_payload(path)
        if actual_payload != expected["payload"]:
            raise RuntimeError(
                f"preparation artifact payload changed after preparation: {name}"
            )
        records[name] = record
    return records


def verify_correctnav_model(payload: dict[str, Any]) -> dict[str, Any]:
    model = payload["correctnav"]
    root = Path(model["checkpoint_root"])
    result = tree_record(root)
    if result["file_count"] != int(model["file_count"]):
        raise RuntimeError("CorrectNav checkpoint file count mismatch")
    if result["total_bytes"] != int(model["total_bytes"]):
        raise RuntimeError("CorrectNav checkpoint total byte count mismatch")
    result["critical_files"] = {
        shard["name"]: file_record(
            root / shard["name"],
            expected_sha256=shard["sha256"],
            expected_bytes=shard["bytes"],
        )
        for shard in model["model_shards"]
    }
    result["critical_files"]["config.json"] = file_record(
        root / "config.json", expected_sha256=model["config_sha256"]
    )
    result["critical_files"]["model.safetensors.index.json"] = file_record(
        root / "model.safetensors.index.json", expected_sha256=model["index_sha256"]
    )
    return result


def verify_siglip(payload: dict[str, Any]) -> dict[str, Any]:
    root = Path(payload["path"])
    result = tree_record(root)
    if result["file_count"] != int(payload["file_count"]):
        raise RuntimeError("SigLIP file count mismatch")
    if result["total_bytes"] != int(payload["total_bytes"]):
        raise RuntimeError("SigLIP total byte count mismatch")
    result["files"] = {
        item["name"]: file_record(
            root / item["name"],
            expected_sha256=item["sha256"],
            expected_bytes=item["bytes"],
        )
        for item in payload["files"]
    }
    return result


def _episodes(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes")
    if not isinstance(episodes, list):
        raise RuntimeError(f"R2R file has no episode list: {path.resolve()}")
    return episodes


def _scene_identity(episode: dict[str, Any]) -> str:
    scene = str(episode.get("scene_id", ""))
    return Path(scene).stem


def verify_data(payload: dict[str, Any], preparation: dict[str, Any]) -> dict[str, Any]:
    mp3d = payload["mp3d"]
    scene_root = Path(mp3d["scene_root"])
    archive = file_record(
        Path(mp3d["archive"]),
        expected_sha256=mp3d["archive_sha256"],
        expected_bytes=mp3d["archive_bytes"],
    )
    glbs = sorted(scene_root.rglob("*.glb"))
    navmeshes = sorted(scene_root.rglob("*.navmesh"))
    if len(glbs) != int(mp3d["glb_count"]) or len(navmeshes) != int(
        mp3d["navmesh_count"]
    ):
        raise RuntimeError("MP3D extracted GLB/navmesh counts differ from manifest")
    scene_names = {path.stem for path in glbs}
    if len(scene_names) != int(mp3d["scene_count"]):
        raise RuntimeError("MP3D extracted scene count differs from manifest")
    scene_config = preparation["extra_assets"]["mp3d_scene_dataset_config"]
    splits: dict[str, Any] = {}
    for split, expected in payload["r2r_vlnce_v1_3"]["splits"].items():
        if split not in EXPECTED_SPLITS:
            raise RuntimeError(f"unexpected R2R split in data manifest: {split}")
        episode_count, scene_count = EXPECTED_SPLITS[split]
        record = file_record(
            Path(expected["file"]),
            expected_sha256=expected["sha256"],
            expected_bytes=expected["bytes"],
        )
        episodes = _episodes(Path(expected["file"]))
        actual_scenes = {_scene_identity(row) for row in episodes}
        if len(episodes) != episode_count or len(actual_scenes) != scene_count:
            raise RuntimeError(
                f"R2R {split} count mismatch: episodes={len(episodes)}, "
                f"scenes={len(actual_scenes)}"
            )
        if int(expected["episode_count"]) != episode_count or int(
            expected["scene_count"]
        ) != scene_count:
            raise RuntimeError(f"R2R {split} manifest count is not the frozen count")
        record.update({"episode_count": episode_count, "scene_count": scene_count})
        splits[split] = record
    return {
        "archive": archive,
        "scene_tree": tree_record(scene_root),
        "scene_count": len(scene_names),
        "glb_count": len(glbs),
        "navmesh_count": len(navmeshes),
        "scene_dataset_config": file_record(
            Path(scene_config["path"]), expected_sha256=scene_config["sha256"]
        ),
        "r2r_splits": splits,
    }


def verify_feature_lineage(root: Path) -> dict[str, Any]:
    result: dict[str, Any] = {"training_indices": {}, "cache_validations": {}}
    feature_root = root / "runtime/correctnav/fis_cache/features/index"
    validation_root = root / "runtime/correctnav/fis_cache/validation"
    for split, episode_count in EXPECTED_CACHE_EPISODES.items():
        manifest_path = feature_root / f"{split}_manifest.json"
        manifest = json_payload(manifest_path)
        expected_goal_supervision = {
            "visibility_proxy_classes": 2,
            "relative_direction_bins": 8,
            "distance_bins": 5,
            "distance_edges_m": [1.0, 3.0, 5.0, 10.0],
            "goal_coordinates_exposed_as_model_input": False,
        }
        if (
            manifest.get("status") != "complete"
            or manifest.get("split") != split
            or int(manifest.get("episode_count", -1)) != episode_count
            or manifest.get("future_frame_leakage") is not False
            or manifest.get("sample_count") != manifest.get("unique_sample_identity_count")
            or manifest.get("goal_auxiliary_supervision") != expected_goal_supervision
        ):
            raise RuntimeError(f"invalid frozen feature index manifest: {manifest_path}")
        index_path = Path(manifest["sample_index"])
        index_record = file_record(
            index_path, expected_sha256=manifest["sample_index_sha256"]
        )
        result["training_indices"][split] = {
            "manifest": file_record(manifest_path),
            "index": index_record,
            "episode_count": episode_count,
            "sample_count": int(manifest["sample_count"]),
            "future_frame_leakage": False,
        }
        for stage in ("rgbd", "depth", "point"):
            path = validation_root / f"{stage}_{split}.json"
            validation = json_payload(path)
            if (
                validation.get("status") != "complete"
                or validation.get("stage") != stage
                or validation.get("split") != split
                or int(validation.get("episode_count", -1)) != episode_count
                or int(validation.get("frame_count", -1))
                != EXPECTED_CACHE_FRAMES[split]
                or validation.get("future_frame_leakage") is not False
            ):
                raise RuntimeError(f"invalid cache validation: {path}")
            raw_index = Path(str(validation.get("index_jsonl", "")))
            if (
                not raw_index.is_file()
                or validation.get("index_sha256") != file_sha(raw_index)
            ):
                raise RuntimeError(f"cache validation index/frame audit failed: {path}")
            result_records = validation.get("result_json", [])
            if len(result_records) != 6:
                raise RuntimeError(f"cache validation shard coverage is not 6/6: {path}")
            for record in result_records:
                file_record(Path(record["path"]), expected_sha256=record["sha256"])
            if stage == "rgbd":
                if int(validation.get("result_requested_episode_count", -1)) != episode_count:
                    raise RuntimeError(f"RGB-D cache coverage contract failed: {path}")
            elif stage == "depth":
                expected_contract = {
                    "checkpoint_sha256": DEPTH_CHECKPOINT_SHA256,
                    "encoder_input_size": 256,
                    "tokens_per_frame": 16,
                    "token_dim": 128,
                    "encoder_frozen_bitwise_unchanged": True,
                }
                if (
                    validation.get("depth_contract") != expected_contract
                    or int(validation.get("route_reference_count", -1)) != episode_count
                    or int(validation.get("shared_route_count", 0)) <= 0
                    or validation.get("shared_route_count")
                    != validation.get("result_route_count")
                    or int(validation.get("validated_token_payload_count", 0)) <= 0
                ):
                    raise RuntimeError(f"depth cache contract failed: {path}")
            else:
                expected_contract = {
                    "zplusm_weights_sha256": ZPLUSM_SHA256,
                    "sonata_checkpoint_sha256": SONATA_SHA256,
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
                if (
                    validation.get("point_contract") != expected_contract
                    or int(validation.get("route_reference_count", -1)) != episode_count
                    or int(validation.get("shared_route_count", 0)) <= 0
                    or validation.get("shared_route_count")
                    != validation.get("result_route_count")
                    or int(validation.get("validated_token_payload_count", 0)) <= 0
                    or int(validation.get("snapshot_count", 0)) <= 0
                ):
                    raise RuntimeError(f"point cache contract failed: {path}")
            result["cache_validations"][f"{stage}_{split}"] = {
                "validation": file_record(path),
                "raw_index": file_record(raw_index),
                "result_shards": len(result_records),
            }
    return result


def build_snapshot(args: argparse.Namespace) -> dict[str, Any]:
    preparation_path = require_file(args.preparation_manifest)
    preparation_record = file_record(
        preparation_path, expected_sha256=PREPARATION_SHA256
    )
    preparation = json_payload(preparation_path)
    if preparation.get("status") != "complete":
        raise RuntimeError("preparation manifest is not complete")

    model_path = resolve_manifest(
        args.model_assets_manifest, preparation, "model_assets"
    )
    siglip_path = resolve_manifest(args.siglip_manifest, preparation, "siglip")
    data_path = resolve_manifest(args.data_manifest, preparation, "data")
    model_manifest, model_payload = verify_child_manifest(
        model_path, preparation, "model_assets"
    )
    siglip_manifest, siglip_payload = verify_child_manifest(
        siglip_path, preparation, "siglip"
    )
    data_manifest, data_payload = verify_child_manifest(data_path, preparation, "data")

    ddppo = model_payload["ddppo_depth"]
    source_commits = preparation["sources"]
    snapshot = {
        "preparation_manifest": preparation_record,
        "preparation_artifacts": verify_all_preparation_artifacts(preparation),
        "asset_manifests": {
            "model_assets": model_manifest,
            "siglip": siglip_manifest,
            "data": data_manifest,
        },
        "correctnav_model": verify_correctnav_model(model_payload),
        "siglip": verify_siglip(siglip_payload),
        "ddppo_depth": file_record(
            Path(ddppo["path"]),
            expected_sha256=ddppo["sha256"],
            expected_bytes=ddppo["bytes"],
        ),
        "geometry_models": {
            "zplusm": file_record(
                args.project_root / "20260723/model/model.safetensors",
                expected_sha256=ZPLUSM_SHA256,
            ),
            "mvsplat_checkpoint": file_record(
                args.project_root / "20260723/dependencies/mvsplat/re10k.ckpt",
                expected_sha256=MVSPLAT_CHECKPOINT_SHA256,
            ),
            "mvsplat_config": file_record(
                args.project_root / "20260723/dependencies/mvsplat/costvolume_re10k.yaml",
                expected_sha256=MVSPLAT_CONFIG_SHA256,
            ),
            "sonata": file_record(
                args.project_root / "runtime/ptv3/checkpoints/sonata.pth",
                expected_sha256=SONATA_SHA256,
            ),
        },
        "data": verify_data(data_payload, preparation),
        "feature_lineage": verify_feature_lineage(args.project_root.resolve()),
        "external_source": {
            "correctnav": declared_source_tree_record(
                Path(source_commits["CorrectNav"]["path"]),
                declared_commit=source_commits["CorrectNav"]["commit"],
                expected_commit=CORRECTNAV_COMMIT,
            ),
            "vlnce": declared_source_tree_record(
                Path(source_commits["VLN-CE"]["path"]),
                declared_commit=source_commits["VLN-CE"]["commit"],
                expected_commit=VLNCE_COMMIT,
            ),
            "habitat_lab": git_record(
                Path(source_commits["Habitat-Lab"]["path"]),
                source_commits["Habitat-Lab"]["commit"],
            ),
            "sonata": git_record(
                args.project_root / "runtime/ptv3/sonata", SONATA_COMMIT
            ),
        },
        "fixed_expected_hashes": {
            "preparation": PREPARATION_SHA256,
            "zplusm": ZPLUSM_SHA256,
            "mvsplat_checkpoint": MVSPLAT_CHECKPOINT_SHA256,
            "mvsplat_config": MVSPLAT_CONFIG_SHA256,
            "sonata": SONATA_SHA256,
        },
    }
    return snapshot


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=REPO)
    parser.add_argument("--preparation-manifest", type=Path, required=True)
    parser.add_argument("--model-assets-manifest", type=Path)
    parser.add_argument("--siglip-manifest", type=Path)
    parser.add_argument("--data-manifest", type=Path)
    parser.add_argument("--expected-audit", type=Path)
    parser.add_argument("--expected-audit-sha256", default="")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.project_root = args.project_root.resolve()

    expected_record: dict[str, Any] | None = None
    expected_snapshot: dict[str, Any] | None = None
    if args.expected_audit is not None:
        expected_record = file_record(
            args.expected_audit,
            expected_sha256=args.expected_audit_sha256 or None,
        )
        expected_payload = json_payload(args.expected_audit)
        if expected_payload.get("status") != "complete":
            raise RuntimeError("expected pre-freeze asset audit is not complete")
        expected_snapshot = expected_payload.get("snapshot")
        if not isinstance(expected_snapshot, dict):
            raise RuntimeError("expected pre-freeze asset audit has no snapshot")
        if canonical_sha(expected_snapshot) != expected_payload.get("snapshot_sha256"):
            raise RuntimeError("expected pre-freeze asset snapshot digest is invalid")

    snapshot = build_snapshot(args)
    snapshot_sha = canonical_sha(snapshot)
    if expected_snapshot is not None and snapshot != expected_snapshot:
        raise RuntimeError(
            "formal asset preflight differs from the frozen pre-freeze snapshot: "
            f"{snapshot_sha} != {canonical_sha(expected_snapshot)}"
        )

    payload = {
        "schema": "nav3r-correctnav-fis-formal-asset-audit/v1",
        "status": "complete",
        "scope": "all immutable model/data/code/cache-lineage assets used by the frozen formal panel",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "comparison": (
            {
                "status": "exact_match",
                "expected_audit": expected_record,
                "expected_snapshot_sha256": canonical_sha(expected_snapshot),
            }
            if expected_snapshot is not None
            else {"status": "pre_freeze_snapshot"}
        ),
        "snapshot_sha256": snapshot_sha,
        "snapshot": snapshot,
    }
    output = args.output.resolve()
    if output.exists():
        existing = json_payload(output)
        if (
            existing.get("status") != "complete"
            or existing.get("snapshot_sha256") != snapshot_sha
            or existing.get("snapshot") != snapshot
        ):
            raise FileExistsError(
                f"asset audit output exists with different content: {output}"
            )
        print(json.dumps(existing, ensure_ascii=False, indent=2))
        return
    atomic_json(output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
