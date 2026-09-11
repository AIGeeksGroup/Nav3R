#!/usr/bin/env python3
"""Strictly validate a completed remote FIS cache stage without loading tensors."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


DEPTH_CHECKPOINT_SHA256 = (
    "f5b1fec8b7a169c5bb96a17d4afde94da3115d77958c944b0f595f7999458b4a"
)
DEPTH_ENCODER_INPUT_SIZE = 256
DEPTH_TOKEN_SHAPE = (16, 128)
ZPLUSM_WEIGHTS_SHA256 = (
    "68d306536b2652ce9f4a0f70ab59ad8aa221cd989a144147dfe1a33eecfcade1"
)
SONATA_CHECKPOINT_SHA256 = (
    "c5ced5acdae30d1c469713398073a866e25e6e414e23feed5dc025373657ac50"
)
POINT_TOKEN_SHAPE = (64, 1088)
POINT_SLOW_INTERVAL = 4
POINT_MAX_WINDOW_FRAMES = 8
POINT_MIN_TRUSTED_VOXELS = 128


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def route_key(record: dict[str, Any]) -> str:
    return canonical_sha(
        {
            "scene_id": record["scene_id"],
            "trajectory_id": record["trajectory_id"],
            "start_position": record["start_position"],
            "start_rotation": record["start_rotation"],
            "reference_path": record["reference_path"],
        }
    )


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def require_nonempty(path: Path) -> None:
    if not path.is_file() or path.stat().st_size <= 0:
        raise FileNotFoundError(f"missing/empty cache artifact: {path}")


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def validate_result_set(
    paths: list[Path], *, split: str, stage: str, num_shards: int
) -> dict[str, Any]:
    if len(paths) != num_shards:
        raise RuntimeError(f"{stage} result count {len(paths)} != {num_shards}")
    results = [load_json(path) for path in paths]
    shard_indices = {int(result["shard_index"]) for result in results}
    if shard_indices != set(range(num_shards)):
        raise RuntimeError(f"{stage} shard set mismatch: {sorted(shard_indices)}")
    for path, result in zip(paths, results):
        if result.get("status") != "complete" or result.get("split") != split:
            raise RuntimeError(f"incomplete/mismatched {stage} result: {path}")
        if int(result.get("num_shards", -1)) != num_shards:
            raise RuntimeError(f"num_shards mismatch in {path}")
        if stage == "point" and int(result.get("failed_routes", 0)) != 0:
            raise RuntimeError(f"point result retains failed routes: {path}")
        if stage == "depth" and not result.get("frozen_bitwise_unchanged", False):
            raise RuntimeError(f"depth encoder mutation proof failed: {path}")
        if stage == "depth" and (
            int(result.get("encoder_input_size", -1)) != DEPTH_ENCODER_INPUT_SIZE
            or tuple(result.get("encoder_output_shape", ())) != (128, 4, 4)
            or result.get("encoder_parameter_sha256_before")
            != result.get("encoder_parameter_sha256_after")
        ):
            raise RuntimeError(f"depth encoder contract mismatch: {path}")
        if stage == "point" and not result.get("sonata_bitwise_unchanged", False):
            raise RuntimeError(f"Sonata mutation proof failed: {path}")
        if stage == "point" and (
            int(result.get("snapshot_count", -1)) < 0
            or (
                int(result.get("snapshot_count", 0)) == 0
                and int(result.get("masked_route_count", -1))
                != int(result.get("route_count", -2))
            )
            or result.get("sonata_parameter_sha256_before")
            != result.get("sonata_parameter_sha256_after")
        ):
            raise RuntimeError(f"point snapshot/frozen contract mismatch: {path}")
        if stage in {"depth", "point"} and (
            int(result.get("materialized_routes", 0))
            + int(result.get("already_complete_routes", 0))
            + int(result.get("failed_routes", 0))
            != int(result.get("route_count", -1))
        ):
            raise RuntimeError(f"route accounting mismatch: {path}")
        if stage == "rgbd" and (
            int(result.get("materialized_episode_count", 0))
            + int(result.get("already_complete_episode_count", 0))
            != int(result.get("requested_episode_count", -1))
        ):
            raise RuntimeError(f"RGB-D shard episode accounting mismatch: {path}")
    scene_sets = [set(result.get("shard_scenes", [])) for result in results]
    for left in range(len(scene_sets)):
        for right in range(left + 1, len(scene_sets)):
            overlap = scene_sets[left].intersection(scene_sets[right])
            if overlap:
                raise RuntimeError(
                    f"scene-level shard overlap {left}/{right}: {sorted(overlap)[:3]}"
                )
    audit = {
        "result_json": [
            {"path": str(path.resolve()), "sha256": file_sha(path)} for path in paths
        ],
        "shard_scene_count": sum(len(scenes) for scenes in scene_sets),
    }
    if stage == "rgbd":
        audit["result_requested_episode_count"] = sum(
            int(result["requested_episode_count"]) for result in results
        )
    elif stage == "depth":
        audit["result_route_count"] = sum(int(result["route_count"]) for result in results)
        audit["depth_contract"] = {
            "checkpoint_sha256": DEPTH_CHECKPOINT_SHA256,
            "encoder_input_size": DEPTH_ENCODER_INPUT_SIZE,
            "tokens_per_frame": DEPTH_TOKEN_SHAPE[0],
            "token_dim": DEPTH_TOKEN_SHAPE[1],
            "encoder_frozen_bitwise_unchanged": True,
        }
    else:
        audit["result_route_count"] = sum(int(result["route_count"]) for result in results)
        audit["result_snapshot_count"] = sum(
            int(result.get("snapshot_count", 0)) for result in results
        )
        audit["result_skipped_snapshot_count"] = sum(
            int(result.get("skipped_snapshot_count", 0)) for result in results
        )
        audit["result_masked_route_count"] = sum(
            int(result.get("masked_route_count", 0)) for result in results
        )
        audit["point_contract"] = {
            "zplusm_weights_sha256": ZPLUSM_WEIGHTS_SHA256,
            "sonata_checkpoint_sha256": SONATA_CHECKPOINT_SHA256,
            "tokens_per_snapshot": POINT_TOKEN_SHAPE[0],
            "token_dim": POINT_TOKEN_SHAPE[1],
            "slow_interval": POINT_SLOW_INTERVAL,
            "max_window_frames": POINT_MAX_WINDOW_FRAMES,
            "minimum_required_trusted_voxels": POINT_MIN_TRUSTED_VOXELS,
            "insufficient_snapshot_policy": "skip refresh and retain the latest earlier causal point memory; never lower the trusted-voxel threshold",
            "all_invalid_route_policy": "retain full episode with point tokens masked; never lower geometric validity thresholds",
            "future_frame_leakage": False,
            "sonata_frozen_bitwise_unchanged": True,
        }
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("rgbd", "depth", "point"), required=True)
    parser.add_argument("--split", choices=("train", "val_seen"), required=True)
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--result-json", type=Path, nargs="+", required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    records = load_jsonl(args.index_jsonl)
    torch = None
    if args.stage in {"depth", "point"}:
        import torch as torch_module

        torch = torch_module
    if len(records) != args.expected_episodes:
        raise RuntimeError(
            f"index episode count {len(records)} != {args.expected_episodes}"
        )
    identities = [str(record["sample_identity_sha256"]) for record in records]
    if len(set(identities)) != len(identities):
        raise RuntimeError("source index contains duplicate episode identities")
    if any(record.get("split") != args.split for record in records):
        raise RuntimeError("source index split mismatch")

    result_audit = validate_result_set(
        sorted(args.result_json),
        split=args.split,
        stage=args.stage,
        num_shards=args.num_shards,
    )
    if args.stage == "rgbd" and (
        result_audit["result_requested_episode_count"] != args.expected_episodes
    ):
        raise RuntimeError(
            "RGB-D result total does not cover the expected split: "
            f"{result_audit['result_requested_episode_count']} != {args.expected_episodes}"
        )
    frame_count = snapshot_count = skipped_snapshot_count = masked_route_reference_count = route_reference_count = 0
    shared_route_manifests: set[Path] = set()
    validated_token_payloads: set[Path] = set()
    validated_point_routes: dict[Path, dict[str, Any]] = {}
    for record in records:
        episode_root = Path(record["cache_paths"]["episode_root"])
        trajectory_path = episode_root / "trajectory.json"
        require_nonempty(trajectory_path)
        trajectory = load_json(trajectory_path)
        if (
            trajectory.get("status") != "complete"
            or trajectory.get("split") != args.split
            or trajectory.get("sample_identity_sha256")
            != record["sample_identity_sha256"]
        ):
            raise RuntimeError(f"trajectory identity/split mismatch: {trajectory_path}")
        frames = int(trajectory["frame_count"])
        actions = trajectory.get("actions", [])
        if len(actions) != frames + 1 or int(actions[-1]) != 0:
            raise RuntimeError(f"trajectory action contract mismatch: {trajectory_path}")
        if args.stage == "rgbd":
            pose_path = episode_root / "poses.jsonl"
            require_nonempty(pose_path)
            with pose_path.open("r", encoding="utf-8") as handle:
                pose_rows = sum(bool(line.strip()) for line in handle)
            if pose_rows != frames:
                raise RuntimeError(f"pose/frame count mismatch: {episode_root}")
            for frame in range(frames):
                require_nonempty(episode_root / "rgb" / f"{frame:05d}.jpg")
                require_nonempty(episode_root / "depth" / f"{frame:05d}.npz")
        elif args.stage == "depth":
            reference_path = episode_root / "features" / "depth_route.json"
            require_nonempty(reference_path)
            reference = load_json(reference_path)
            if reference.get("sample_identity_sha256") != record["sample_identity_sha256"]:
                raise RuntimeError(f"depth reference identity mismatch: {reference_path}")
            shared_tokens = Path(reference["shared_depth_tokens"])
            shared_manifest = Path(reference["shared_manifest"])
            expected_suffix = (
                args.split,
                Path(record["scene_id"]).stem,
                route_key(record),
                "depth",
                "manifest.json",
            )
            if (
                tuple(shared_manifest.parts[-5:]) != expected_suffix
                or shared_tokens.resolve()
                != (shared_manifest.parent / "depth_tokens.pt").resolve()
            ):
                raise RuntimeError(f"depth shared-route path mismatch: {reference_path}")
            shared_route_manifests.add(shared_manifest.resolve())
            require_nonempty(shared_tokens)
            require_nonempty(shared_manifest)
            manifest = load_json(shared_manifest)
            if (
                manifest.get("status") != "complete"
                or manifest.get("route_identity_sha256") != route_key(record)
                or int(manifest["frame_count"]) != frames
                or manifest.get("split") != args.split
                or manifest.get("checkpoint_sha256") != DEPTH_CHECKPOINT_SHA256
                or int(manifest.get("encoder_input_size", -1))
                != DEPTH_ENCODER_INPUT_SIZE
                or tuple(manifest.get("token_shape", ()))
                != (frames, *DEPTH_TOKEN_SHAPE)
                or not manifest.get("encoder_parameter_sha256")
            ):
                raise RuntimeError(f"depth shared manifest mismatch: {shared_manifest}")
            if not manifest.get("encoder_frozen", False):
                raise RuntimeError(f"depth encoder not frozen: {shared_manifest}")
            resolved_tokens = shared_tokens.resolve()
            if resolved_tokens not in validated_token_payloads:
                payload = torch.load(
                    shared_tokens, map_location="cpu", weights_only=False
                )
                tokens = payload.get("tokens")
                valid_mask = payload.get("valid_mask")
                if (
                    payload.get("schema")
                    != "nav3r-correctnav-fis-depth-tokens/v1"
                    or payload.get("route_identity_sha256") != route_key(record)
                    or payload.get("split") != args.split
                    or int(payload.get("encoder_input_size", -1))
                    != DEPTH_ENCODER_INPUT_SIZE
                    or not torch.is_tensor(tokens)
                    or tuple(tokens.shape) != (frames, *DEPTH_TOKEN_SHAPE)
                    or tokens.dtype != torch.float16
                    or not bool(torch.isfinite(tokens).all())
                    or not torch.is_tensor(valid_mask)
                    or tuple(valid_mask.shape) != (frames, DEPTH_TOKEN_SHAPE[0])
                    or valid_mask.dtype != torch.bool
                ):
                    raise RuntimeError(f"depth tensor payload mismatch: {shared_tokens}")
                validated_token_payloads.add(resolved_tokens)
            route_reference_count += 1
        else:
            reference_path = episode_root / "features" / "point_route.json"
            require_nonempty(reference_path)
            reference = load_json(reference_path)
            if reference.get("sample_identity_sha256") != record["sample_identity_sha256"]:
                raise RuntimeError(f"point reference identity mismatch: {reference_path}")
            shared_manifest = Path(reference["shared_manifest"])
            route_identity = route_key(record)
            expected_suffix = (
                args.split,
                Path(record["scene_id"]).stem,
                route_identity,
                "point",
                "manifest.json",
            )
            if tuple(shared_manifest.parts[-5:]) != expected_suffix:
                raise RuntimeError(f"point shared-route path mismatch: {reference_path}")
            resolved_manifest = shared_manifest.resolve()
            shared_route_manifests.add(resolved_manifest)
            cached_route = validated_point_routes.get(resolved_manifest)
            if cached_route is not None:
                if (
                    cached_route["route_identity_sha256"] != route_identity
                    or int(cached_route["frame_count"]) != frames
                    or reference.get(
                        "point_available", cached_route["point_available"]
                    )
                    is not cached_route["point_available"]
                ):
                    raise RuntimeError(
                        f"reused point route/reference mismatch: {reference_path}"
                    )
                if cached_route["point_available"]:
                    if (
                        Path(str(reference.get("latest_point_package", ""))).resolve()
                        != cached_route["latest_point_package"]
                        or Path(str(reference.get("latest_ptv3_tokens", ""))).resolve()
                        != cached_route["latest_ptv3_tokens"]
                    ):
                        raise RuntimeError(
                            f"point reference latest snapshot mismatch: {reference_path}"
                        )
                elif (
                    reference.get("latest_point_package") not in {None, ""}
                    or reference.get("latest_ptv3_tokens") not in {None, ""}
                ):
                    raise RuntimeError(
                        f"masked point reference retains token paths: {reference_path}"
                    )
                snapshot_count += int(cached_route["snapshot_count"])
                skipped_snapshot_count += int(
                    cached_route["skipped_snapshot_count"]
                )
                masked_route_reference_count += int(cached_route["masked_route"])
                route_reference_count += 1
                frame_count += frames
                continue
            require_nonempty(shared_manifest)
            manifest = load_json(shared_manifest)
            if (
                manifest.get("status") != "complete"
                or manifest.get("route_identity_sha256") != route_identity
                or manifest.get("future_frame_leakage") is not False
                or int(manifest["frame_count"]) != frames
                or not manifest.get("sonata_frozen", False)
                or manifest.get("split") != args.split
                or manifest.get("zplusm_weights_sha256") != ZPLUSM_WEIGHTS_SHA256
                or manifest.get("sonata_checkpoint_sha256")
                != SONATA_CHECKPOINT_SHA256
                or not manifest.get("sonata_parameter_sha256")
                or int(manifest.get("slow_interval", -1)) != POINT_SLOW_INTERVAL
                or int(manifest.get("max_window_frames", -1))
                != POINT_MAX_WINDOW_FRAMES
            ):
                raise RuntimeError(f"point shared manifest mismatch: {shared_manifest}")
            snapshots = manifest.get("snapshots", [])
            point_available = manifest.get("point_available", bool(snapshots))
            if bool(snapshots) != bool(point_available):
                raise RuntimeError(f"point availability/snapshot mismatch: {shared_manifest}")
            if snapshots and manifest.get("masked_route") not in {None, False}:
                raise RuntimeError(f"available point route is incorrectly masked: {shared_manifest}")
            if not snapshots and (
                manifest.get("masked_route") is not True
                or manifest.get("masked_route_reason")
                != "no_valid_causal_point_snapshot"
                or manifest.get("all_invalid_route_policy")
                != "retain full episode with point tokens masked; never lower geometric validity thresholds"
            ):
                raise RuntimeError(f"point route has no snapshots or mask proof: {shared_manifest}")
            if reference.get("point_available", bool(snapshots)) is not bool(snapshots):
                raise RuntimeError(f"point reference availability mismatch: {reference_path}")
            if snapshots:
                latest = snapshots[-1]
                if (
                    Path(str(reference.get("latest_point_package", ""))).resolve()
                    != Path(latest["canonical_package"]).resolve()
                    or Path(str(reference.get("latest_ptv3_tokens", ""))).resolve()
                    != Path(latest["ptv3_tokens"]).resolve()
                ):
                    raise RuntimeError(f"point reference latest snapshot mismatch: {reference_path}")
            elif (
                reference.get("latest_point_package") not in {None, ""}
                or reference.get("latest_ptv3_tokens") not in {None, ""}
            ):
                raise RuntimeError(f"masked point reference retains token paths: {reference_path}")
            refresh_steps = [int(snapshot["refresh_step"]) for snapshot in snapshots]
            if refresh_steps != sorted(set(refresh_steps)) or (
                refresh_steps and refresh_steps[-1] >= frames
            ):
                raise RuntimeError(f"invalid causal refresh sequence: {shared_manifest}")
            for snapshot in snapshots:
                refresh = int(snapshot["refresh_step"])
                start = int(snapshot["source_frame_start"])
                stop = int(snapshot["source_frame_stop"])
                if (
                    stop != refresh + 1
                    or start != max(0, stop - POINT_MAX_WINDOW_FRAMES)
                    or stop - start > POINT_MAX_WINDOW_FRAMES
                    or not (refresh % POINT_SLOW_INTERVAL == 0 or refresh == frames - 1)
                    or tuple(snapshot.get("token_shape", ())) != POINT_TOKEN_SHAPE
                ):
                    raise RuntimeError(f"point snapshot causal/token contract mismatch: {shared_manifest}")
                canonical = Path(snapshot["canonical_package"])
                tokens = Path(snapshot["ptv3_tokens"])
                expected_snapshot_root = (
                    shared_manifest.parent / "snapshots" / f"refresh_{refresh:05d}"
                ).resolve()
                if (
                    canonical.resolve()
                    != (expected_snapshot_root / "zplusm_scene_input.npz").resolve()
                    or tokens.resolve()
                    != (expected_snapshot_root / "ptv3_tokens.pt").resolve()
                ):
                    raise RuntimeError(
                        f"point snapshot path escapes its shared route: {shared_manifest}"
                    )
                require_nonempty(canonical)
                require_nonempty(tokens)
                resolved_tokens = tokens.resolve()
                if resolved_tokens not in validated_token_payloads:
                    payload = torch.load(tokens, map_location="cpu", weights_only=False)
                    token_values = payload.get("tokens")
                    valid_mask = payload.get("valid_mask")
                    locations = payload.get("token_locations_canonical_agent_m")
                    if (
                        payload.get("schema")
                        != "nav3r-correctnav-fis-ptv3-tokens/v1"
                        or payload.get("route_identity_sha256") != route_identity
                        or payload.get("split") != args.split
                        or int(payload.get("refresh_step", -1)) != refresh
                        or int(payload.get("source_frame_start", -1)) != start
                        or int(payload.get("source_frame_stop", -1)) != stop
                        or int(payload.get("backbone_feature_dim", -1))
                        != POINT_TOKEN_SHAPE[1]
                        or not torch.is_tensor(token_values)
                        or tuple(token_values.shape) != POINT_TOKEN_SHAPE
                        or token_values.dtype != torch.float16
                        or not bool(torch.isfinite(token_values).all())
                        or not torch.is_tensor(valid_mask)
                        or tuple(valid_mask.shape) != (POINT_TOKEN_SHAPE[0],)
                        or valid_mask.dtype != torch.bool
                        or not bool(valid_mask.any())
                        or not torch.is_tensor(locations)
                        or tuple(locations.shape) != (POINT_TOKEN_SHAPE[0], 3)
                        or locations.dtype != torch.float32
                        or not bool(torch.isfinite(locations).all())
                    ):
                        raise RuntimeError(f"point tensor payload mismatch: {tokens}")
                    validated_token_payloads.add(resolved_tokens)
                snapshot_manifest = tokens.parent / "manifest.json"
                require_nonempty(snapshot_manifest)
                snapshot_row = load_json(snapshot_manifest)
                if (
                    snapshot_row.get("status") != "complete"
                    or int(snapshot_row.get("refresh_step", -1)) != refresh
                    or Path(snapshot_row.get("canonical_package", "")) != canonical
                    or Path(snapshot_row.get("ptv3_tokens", "")) != tokens
                ):
                    raise RuntimeError(f"point snapshot manifest mismatch: {snapshot_manifest}")
            skipped_snapshots = manifest.get("skipped_snapshots", [])
            skipped_refresh_steps = [
                int(snapshot["refresh_step"]) for snapshot in skipped_snapshots
            ]
            if (
                skipped_refresh_steps != sorted(set(skipped_refresh_steps))
                or set(skipped_refresh_steps).intersection(refresh_steps)
            ):
                raise RuntimeError(f"invalid skipped point refresh sequence: {shared_manifest}")
            for snapshot in skipped_snapshots:
                refresh = int(snapshot["refresh_step"])
                start = int(snapshot["source_frame_start"])
                stop = int(snapshot["source_frame_stop"])
                trusted = int(snapshot.get("trusted_voxels", -1))
                minimum = int(snapshot.get("minimum_required_trusted_voxels", -1))
                reason = snapshot.get("reason")
                if (
                    reason not in {"insufficient_trusted_voxels", "degenerate_causal_sim3"}
                    or refresh < 0
                    or refresh >= frames
                    or stop != refresh + 1
                    or start != max(0, stop - POINT_MAX_WINDOW_FRAMES)
                    or not (refresh % POINT_SLOW_INTERVAL == 0 or refresh == frames - 1)
                ):
                    raise RuntimeError(f"invalid skipped point snapshot: {shared_manifest}")
                if reason == "insufficient_trusted_voxels" and (
                    minimum != POINT_MIN_TRUSTED_VOXELS
                    or trusted < 0
                    or trusted >= minimum
                ):
                    raise RuntimeError(f"invalid trusted-voxel skip: {shared_manifest}")
            if any(
                snapshot.get("reason") == "insufficient_trusted_voxels"
                for snapshot in skipped_snapshots
            ) and (
                int(manifest.get("minimum_required_trusted_voxels", -1))
                != POINT_MIN_TRUSTED_VOXELS
                or manifest.get("insufficient_snapshot_policy")
                != "skip refresh and retain the latest earlier causal point memory; never lower the trusted-voxel threshold"
            ):
                raise RuntimeError(f"point skip policy mismatch: {shared_manifest}")
            if not snapshots:
                if frames >= 3 and not skipped_snapshots:
                    raise RuntimeError(f"masked point route lacks skip evidence: {shared_manifest}")
                masked_route_reference_count += 1
            snapshot_count += len(snapshots)
            skipped_snapshot_count += len(skipped_snapshots)
            route_reference_count += 1
            validated_point_routes[resolved_manifest] = {
                "route_identity_sha256": route_identity,
                "frame_count": frames,
                "point_available": bool(snapshots),
                "latest_point_package": (
                    Path(snapshots[-1]["canonical_package"]).resolve()
                    if snapshots
                    else None
                ),
                "latest_ptv3_tokens": (
                    Path(snapshots[-1]["ptv3_tokens"]).resolve()
                    if snapshots
                    else None
                ),
                "snapshot_count": len(snapshots),
                "skipped_snapshot_count": len(skipped_snapshots),
                "masked_route": not bool(snapshots),
            }
        frame_count += frames

    if args.stage in {"depth", "point"} and (
        len(shared_route_manifests) != int(result_audit["result_route_count"])
    ):
        raise RuntimeError(
            "shared-route/result accounting mismatch: "
            f"{len(shared_route_manifests)} != {result_audit['result_route_count']}"
        )

    payload = {
        "schema": "nav3r-correctnav-fis-cache-stage-validation/v1",
        "status": "complete",
        "stage": args.stage,
        "split": args.split,
        "episode_count": len(records),
        "frame_count": frame_count,
        "route_reference_count": route_reference_count,
        "shared_route_count": len(shared_route_manifests),
        "validated_token_payload_count": len(validated_token_payloads),
        "snapshot_count": snapshot_count,
        "skipped_snapshot_count": skipped_snapshot_count,
        "masked_route_reference_count": masked_route_reference_count,
        "index_jsonl": str(args.index_jsonl.resolve()),
        "index_sha256": file_sha(args.index_jsonl),
        "future_frame_leakage": False,
        **result_audit,
    }
    atomic_json(args.output, payload)
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
