#!/usr/bin/env python3
"""Materialize causal zplusm point packages and frozen Sonata/PTv3 features.

Each route is streamed once.  A snapshot is emitted at the predeclared slow
refresh cadence from only the observations available at that step.  Predicted
camera centers are aligned to the matching Habitat sensor centers with Sim(3),
then a fixed canonical reference is selected before frozen Sonata/PTv3 runs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from nav3r_fis.point_validity import (  # noqa: E402
    INSUFFICIENT_SNAPSHOT_POLICY,
    MIN_TRUSTED_VOXELS,
    parse_trusted_voxel_shortage,
)


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def load_reusable_snapshot(
    manifest_path: Path, *, refresh_step: int, source_start: int, source_stop: int
) -> dict[str, Any] | None:
    if not manifest_path.is_file():
        return None
    row = json.loads(manifest_path.read_text(encoding="utf-8"))
    canonical = Path(str(row.get("canonical_package", "")))
    tokens = Path(str(row.get("ptv3_tokens", "")))
    if (
        row.get("status") != "complete"
        or int(row.get("refresh_step", -1)) != refresh_step
        or int(row.get("source_frame_start", -1)) != source_start
        or int(row.get("source_frame_stop", -1)) != source_stop
        or tuple(row.get("token_shape", ())) != (64, 1088)
        or not canonical.is_file()
        or canonical.stat().st_size <= 0
        or not tokens.is_file()
        or tokens.stat().st_size <= 0
    ):
        raise RuntimeError(f"existing point snapshot is not safely reusable: {manifest_path}")
    return {key: value for key, value in row.items() if key not in {"schema", "status"}}


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def atomic_torch_save(path: Path, payload: Any, torch: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_records(path: Path, split: str) -> list[dict[str, Any]]:
    records = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if record["split"] != split:
                raise RuntimeError(f"{path} contains a non-{split} record")
            records.append(record)
    return records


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


def parameter_digest(module: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def poses_from_jsonl(path: Path) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    poses = []
    for row in rows:
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = Rotation.from_quat(row["rotation_xyzw"]).as_matrix().astype(np.float32)
        pose[:3, 3] = np.asarray(row["position"], dtype=np.float32)
        poses.append(pose)
    return np.stack(poses) if poses else np.empty((0, 4, 4), dtype=np.float32)


def load_rgb(path: Path, width: int, height: int, torch: Any) -> Any:
    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise FileNotFoundError(path)
    image = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (width, height), interpolation=cv2.INTER_LINEAR)
    return (
        torch.from_numpy(np.ascontiguousarray(image))
        .permute(2, 0, 1)
        .float()
        .div_(255.0)
        .to("cuda:0")
    )


def slice_predictions(predictions: dict[str, Any], start: int, stop: int) -> dict[str, Any]:
    result = {}
    for key, value in predictions.items():
        if hasattr(value, "ndim") and value.ndim >= 2 and value.shape[1] >= stop:
            result[key] = value[:, start:stop]
    return result


def write_canonical_package(
    *, raw_package: Path, canonical_package: Path, sim3: dict[str, Any], known_poses: np.ndarray
) -> dict[str, Any]:
    from nav3r.integration.sim3_alignment import apply_sim3

    with np.load(raw_package, allow_pickle=False) as handle:
        payload = {key: np.asarray(handle[key]) for key in handle.files}
    aligned = apply_sim3(payload["point_cloud_world"], sim3["matrix"]).astype(np.float32)
    center = np.median(aligned, axis=0).astype(np.float32)
    radii = np.linalg.norm(aligned - center, axis=1)
    scale = max(float(np.percentile(radii, 95.0)), 1e-6)
    payload.update(
        point_cloud_world=aligned,
        point_cloud_normalized=((aligned - center) / scale).astype(np.float32),
        point_center=center,
        point_scale=np.asarray([scale], dtype=np.float32),
        poses_c2w=known_poses.astype(np.float32),
        reconstruction_to_habitat_sim3=np.asarray(sim3["matrix"], dtype=np.float32),
    )
    temporary = canonical_package.with_suffix(canonical_package.suffix + ".tmp")
    np.savez_compressed(temporary, **payload)
    produced = Path(str(temporary) + ".npz") if not temporary.exists() else temporary
    os.replace(produced, canonical_package)
    return payload


def link_latest(
    records: list[dict[str, Any]],
    package: Path | None,
    tokens: Path | None,
    route_manifest: Path,
) -> None:
    for record in records:
        episode_root = Path(record["cache_paths"]["episode_root"])
        targets = () if package is None or tokens is None else (
            (package, Path(record["cache_paths"]["point_package"])),
            (tokens, Path(record["cache_paths"]["ptv3_tokens"])),
        )
        for source, target in targets:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.exists():
                if not target.samefile(source):
                    raise FileExistsError(f"refusing to replace non-shared point cache: {target}")
            else:
                os.link(source, target)
        atomic_json(
            episode_root / "features" / "point_route.json",
            {
                "schema": "nav3r-correctnav-fis-point-route-ref/v1",
                "status": "complete",
                "sample_identity_sha256": record["sample_identity_sha256"],
                "split": record["split"],
                "shared_manifest": str(route_manifest),
                "point_available": package is not None and tokens is not None,
                "latest_point_package": str(package) if package is not None else None,
                "latest_ptv3_tokens": str(tokens) if tokens is not None else None,
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val_seen"), required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--zplusm-weights", type=Path, required=True)
    parser.add_argument("--zplusm-weights-sha256", required=True)
    parser.add_argument("--mvsplat-checkpoint", type=Path, required=True)
    parser.add_argument("--mvsplat-config", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint", type=Path, required=True)
    parser.add_argument("--sonata-checkpoint-sha256", required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--max-routes", type=int, default=0)
    parser.add_argument("--slow-interval", type=int, default=4)
    parser.add_argument("--max-window-frames", type=int, default=8)
    parser.add_argument("--point-count", type=int, default=131072)
    parser.add_argument("--image-width", type=int, default=518)
    parser.add_argument("--image-height", type=int, default=392)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    if args.slow_interval < 1 or args.max_window_frames < 3:
        raise ValueError("invalid slow/window configuration")
    if file_sha(args.sonata_checkpoint) != args.sonata_checkpoint_sha256:
        raise RuntimeError("Sonata checkpoint SHA256 mismatch")

    import torch
    from nav3r.integration.navr1_bridge import prepare_navr1_scene_package
    from nav3r.integration.ptv3_bridge import PTV3PreprocessConfig
    from nav3r.integration.ptv3_token_encoder import PTV3TokenEncoder, numpy_ptv3_to_torch
    from nav3r.integration.sim3_alignment import estimate_sim3
    from nav3r.integration.sonata_bridge import (
        prepare_sonata_from_sim3_aligned_navr1_package,
        select_fixed_reference_camera,
    )
    from nav3r.stream_session import StreamSession
    from nav3r.visualization.utils import get_stream3r_model, predictions_to_export_dict

    records = load_records(args.index_jsonl, args.split)
    scenes = sorted({Path(record["scene_id"]).stem for record in records})
    shard_scenes = {
        scene for index, scene in enumerate(scenes)
        if index % args.num_shards == args.shard_index
    }
    groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if Path(record["scene_id"]).stem in shard_scenes:
            groups[route_key(record)].append(record)
    route_items = sorted(groups.items())
    if args.max_routes > 0:
        route_items = route_items[: args.max_routes]
    if not route_items:
        raise RuntimeError("point shard selected no routes")

    zplusm, load_report, load_prefix = get_stream3r_model(
        weights_path=str(args.zplusm_weights), in_chans=6, device=torch.device("cuda:0"),
        strict=False, local_hint_fusion=True, local_hint_hidden_dim=64,
        pose_uncertainty_fusion=False, pose_uncertainty_mass_preserving=False,
    )
    zplusm.eval()
    for parameter in zplusm.parameters():
        parameter.requires_grad_(False)
    point_encoder = PTV3TokenEncoder.from_sonata_pretrained(
        checkpoint=str(args.sonata_checkpoint),
        download_root=str(args.sonata_checkpoint.parent),
        hidden_size=32,
        num_tokens=64,
        freeze_backbone=True,
        enable_flash=False,
        shuffle_orders=False,
    ).to("cuda:0").eval()
    sonata_digest_before = parameter_digest(point_encoder.backbone)
    preprocess = PTV3PreprocessConfig(
        grid_size_m=0.02, max_points=args.point_count, min_points=128,
        min_confidence=1e-5, confidence_percentile=25.0, max_range_m=12.0,
    )

    route_rows = []
    materialized = skipped = failed = masked_routes = snapshots_total = skipped_snapshots_total = reused_snapshots_total = frames_total = 0
    with torch.inference_mode():
        for route, route_records in route_items:
            scene = Path(route_records[0]["scene_id"]).stem
            route_root = args.shared_root / args.split / scene / route / "point"
            route_manifest = route_root / "manifest.json"
            if route_manifest.is_file():
                existing = json.loads(route_manifest.read_text(encoding="utf-8"))
                if existing.get("status") == "complete" and existing.get("route_identity_sha256") == route:
                    snapshots = existing.get("snapshots", [])
                    if snapshots:
                        latest = snapshots[-1]
                        link_latest(route_records, Path(latest["canonical_package"]), Path(latest["ptv3_tokens"]), route_manifest)
                    elif existing.get("point_available") is False and existing.get("masked_route") is True:
                        link_latest(route_records, None, None, route_manifest)
                        masked_routes += 1
                    else:
                        raise RuntimeError(f"complete point route has no snapshots or mask proof: {route_manifest}")
                    skipped += 1
                    snapshots_total += len(snapshots)
                    skipped_snapshots_total += len(existing.get("skipped_snapshots", []))
                    frames_total += int(existing["frame_count"])
                    route_rows.append({"route": route, "state": "already_complete"})
                    continue

            representative = Path(route_records[0]["cache_paths"]["episode_root"])
            trajectory_path = representative / "trajectory.json"
            pose_path = representative / "poses.jsonl"
            if not trajectory_path.is_file() or not pose_path.is_file():
                raise FileNotFoundError(f"RGB-D trajectory is incomplete: {representative}")
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            frame_count = int(trajectory["frame_count"])
            known_poses = poses_from_jsonl(pose_path)
            if len(known_poses) != frame_count:
                raise RuntimeError(f"pose/frame mismatch: {representative}")

            session = StreamSession(zplusm, mode="causal")
            snapshot_rows = []
            skipped_snapshot_rows = []
            route_reused_snapshots = 0
            for step in range(frame_count):
                image = load_rgb(representative / "rgb" / f"{step:05d}.jpg", args.image_width, args.image_height, torch)
                predictions = session.forward_stream(image[None, None])
                scheduled = step % args.slow_interval == 0 or step == frame_count - 1
                if not scheduled:
                    continue
                start = max(0, step + 1 - args.max_window_frames)
                if step + 1 - start < 3:
                    continue
                window_predictions = slice_predictions(predictions, start, step + 1)
                export = predictions_to_export_dict(
                    predictions=window_predictions,
                    image_hw=(args.image_height, args.image_width),
                )
                predicted_w2c = np.asarray(export["extrinsic"], dtype=np.float32)
                if predicted_w2c.shape[-2:] == (3, 4):
                    homogeneous = np.broadcast_to(
                        np.eye(4, dtype=np.float32),
                        predicted_w2c.shape[:-2] + (4, 4),
                    ).copy()
                    homogeneous[..., :3, :4] = predicted_w2c
                    predicted_w2c = homogeneous
                if predicted_w2c.shape[-2:] != (4, 4):
                    raise ValueError(f"unexpected zplusm extrinsic shape: {predicted_w2c.shape}")
                predicted_c2w = np.linalg.inv(predicted_w2c)
                known_window = known_poses[start : step + 1]
                try:
                    sim3 = estimate_sim3(predicted_c2w[:, :3, 3], known_window[:, :3, 3])
                except ValueError:
                    skipped_snapshot_rows.append(
                        {
                            "refresh_step": step,
                            "source_frame_start": start,
                            "source_frame_stop": step + 1,
                            "reason": "degenerate_causal_sim3",
                        }
                    )
                    print(
                        json.dumps(
                            {
                                "route": route,
                                "refresh_step": step,
                                "state": "skipped_degenerate_causal_sim3",
                            }
                        ),
                        flush=True,
                    )
                    continue
                snapshot_root = route_root / "snapshots" / f"refresh_{step:05d}"
                snapshot_root.mkdir(parents=True, exist_ok=True)
                snapshot_manifest_path = snapshot_root / "manifest.json"
                reusable = load_reusable_snapshot(
                    snapshot_manifest_path,
                    refresh_step=step,
                    source_start=start,
                    source_stop=step + 1,
                )
                if reusable is not None:
                    snapshot_rows.append(reusable)
                    route_reused_snapshots += 1
                    print(
                        json.dumps(
                            {
                                "route": route,
                                "refresh_step": step,
                                "state": "already_complete_snapshot",
                            }
                        ),
                        flush=True,
                    )
                    continue
                artifacts = prepare_navr1_scene_package(
                    export_dict=export,
                    output_dir=str(snapshot_root),
                    instruction="",
                    max_points=args.point_count,
                    max_views=args.max_window_frames,
                    image_size=224,
                    zplusm_weights_sha256=args.zplusm_weights_sha256,
                )
                raw_package = Path(artifacts["package"])
                canonical_package = snapshot_root / "zplusm_scene_input.npz"
                payload = write_canonical_package(
                    raw_package=raw_package,
                    canonical_package=canonical_package,
                    sim3=sim3,
                    known_poses=known_window,
                )
                reference = select_fixed_reference_camera(
                    payload,
                    sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
                    camera_poses_c2w_opengl=known_window,
                    config=preprocess,
                    grid_size_candidates_m=(0.05, 0.035, 0.02),
                )
                try:
                    prepared = prepare_sonata_from_sim3_aligned_navr1_package(
                        payload,
                        sim3_reconstruction_to_habitat=np.eye(4, dtype=np.float32),
                        reference_camera_c2w_opengl=reference["selected_pose_c2w_opengl"],
                        config=PTV3PreprocessConfig(**reference["preprocess_config"]),
                    )
                except ValueError as error:
                    shortage = parse_trusted_voxel_shortage(error)
                    if shortage is None:
                        raise
                    actual, minimum = shortage
                    if minimum != MIN_TRUSTED_VOXELS or actual >= minimum:
                        raise RuntimeError(
                            f"unexpected trusted-voxel shortage contract: {error}"
                        ) from error
                    skipped_snapshot = {
                        "refresh_step": step,
                        "source_frame_start": start,
                        "source_frame_stop": step + 1,
                        "reason": "insufficient_trusted_voxels",
                        "trusted_voxels": actual,
                        "minimum_required_trusted_voxels": minimum,
                    }
                    skipped_snapshot_rows.append(skipped_snapshot)
                    print(
                        json.dumps(
                            {
                                "route": route,
                                "refresh_step": step,
                                "state": "skipped_insufficient_trusted_voxels",
                                "trusted_voxels": actual,
                                "minimum_required_trusted_voxels": minimum,
                            }
                        ),
                        flush=True,
                    )
                    continue
                point_input = numpy_ptv3_to_torch(prepared, device="cuda:0")
                frozen = point_encoder.encode_frozen_backbone(point_input)
                tokens = frozen["pooled_backbone_features"][0].detach().cpu().to(torch.float16)
                mask = frozen["point_token_mask"][0].detach().cpu()
                locations = frozen["point_token_locs"][0].detach().cpu().to(torch.float32)
                token_path = snapshot_root / "ptv3_tokens.pt"
                atomic_torch_save(
                    token_path,
                    {
                        "schema": "nav3r-correctnav-fis-ptv3-tokens/v1",
                        "route_identity_sha256": route,
                        "split": args.split,
                        "refresh_step": step,
                        "source_frame_start": start,
                        "source_frame_stop": step + 1,
                        "tokens": tokens,
                        "valid_mask": mask,
                        "token_locations_canonical_agent_m": locations,
                        "backbone_feature_dim": int(frozen["backbone_feature_dim"]),
                    },
                    torch,
                )
                snapshot = {
                    "refresh_step": step,
                    "source_frame_start": start,
                    "source_frame_stop": step + 1,
                    "canonical_package": str(canonical_package),
                    "ptv3_tokens": str(token_path),
                    "reference_camera_index": int(reference["selected_index"]),
                    "reference_camera_pose": np.asarray(reference["selected_pose_c2w_opengl"]).tolist(),
                    "trusted_voxels": int(reference["trusted_voxels"]),
                    "sim3_scale": float(sim3["scale"]),
                    "sim3_rmse_m": float(sim3["rmse_m"]),
                    "point_count": int(len(payload["point_cloud_world"])),
                    "token_shape": list(tokens.shape),
                }
                atomic_json(snapshot_manifest_path, {"schema": "nav3r-correctnav-fis-point-snapshot/v1", "status": "complete", **snapshot})
                snapshot_rows.append(snapshot)
                print(json.dumps({"route": route, "refresh_step": step, "sim3_rmse_m": sim3["rmse_m"]}), flush=True)
            session.clear()
            point_available = bool(snapshot_rows)
            if not point_available and frame_count >= 3 and not skipped_snapshot_rows:
                raise RuntimeError(
                    f"point route has no valid or explicitly skipped refresh: {route}"
                )
            atomic_json(
                route_manifest,
                {
                    "schema": "nav3r-correctnav-fis-point-route/v1",
                    "status": "complete",
                    "route_identity_sha256": route,
                    "split": args.split,
                    "frame_count": frame_count,
                    "slow_interval": args.slow_interval,
                    "max_window_frames": args.max_window_frames,
                    "future_frame_leakage": False,
                    "point_available": point_available,
                    "masked_route": not point_available,
                    "masked_route_reason": (
                        None if point_available else "no_valid_causal_point_snapshot"
                    ),
                    "all_invalid_route_policy": "retain full episode with point tokens masked; never lower geometric validity thresholds",
                    "reconstruction": "causal zplusm RGB prefix without MVSplat future-view refinement",
                    "canonicalization": "camera-center Sim(3) to Habitat plus fixed reference agent frame",
                    "zplusm_weights": str(args.zplusm_weights.resolve()),
                    "zplusm_weights_sha256": args.zplusm_weights_sha256,
                    "sonata_checkpoint": str(args.sonata_checkpoint.resolve()),
                    "sonata_checkpoint_sha256": args.sonata_checkpoint_sha256,
                    "sonata_parameter_sha256": sonata_digest_before,
                    "sonata_frozen": True,
                    "minimum_required_trusted_voxels": MIN_TRUSTED_VOXELS,
                    "insufficient_snapshot_policy": INSUFFICIENT_SNAPSHOT_POLICY,
                    "load_prefix": load_prefix,
                    "zplusm_missing_keys": len(load_report.missing_keys),
                    "zplusm_unexpected_keys": len(load_report.unexpected_keys),
                    "snapshots": snapshot_rows,
                    "skipped_snapshots": skipped_snapshot_rows,
                },
            )
            if point_available:
                latest = snapshot_rows[-1]
                link_latest(route_records, Path(latest["canonical_package"]), Path(latest["ptv3_tokens"]), route_manifest)
            else:
                link_latest(route_records, None, None, route_manifest)
                masked_routes += 1
            materialized += 1
            snapshots_total += len(snapshot_rows)
            skipped_snapshots_total += len(skipped_snapshot_rows)
            reused_snapshots_total += route_reused_snapshots
            frames_total += frame_count
            route_rows.append(
                {
                    "route": route,
                    "state": "materialized",
                    "snapshots": len(snapshot_rows),
                    "skipped_snapshots": len(skipped_snapshot_rows),
                    "reused_snapshots": route_reused_snapshots,
                    "point_available": point_available,
                }
            )

    sonata_digest_after = parameter_digest(point_encoder.backbone)
    if sonata_digest_after != sonata_digest_before:
        raise RuntimeError("frozen Sonata/PTv3 backbone changed during materialization")
    status = "complete" if failed == 0 else "failed"
    atomic_json(
        args.result_json,
        {
            "schema": "nav3r-correctnav-fis-point-materialization-result/v1",
            "status": status,
            "split": args.split,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "shard_scenes": sorted(shard_scenes),
            "route_count": len(route_items),
            "materialized_routes": materialized,
            "already_complete_routes": skipped,
            "failed_routes": failed,
            "masked_route_count": masked_routes,
            "frame_count": frames_total,
            "snapshot_count": snapshots_total,
            "skipped_snapshot_count": skipped_snapshots_total,
            "reused_snapshot_count": reused_snapshots_total,
            "sonata_parameter_sha256_before": sonata_digest_before,
            "sonata_parameter_sha256_after": sonata_digest_after,
            "sonata_bitwise_unchanged": True,
            "routes": route_rows,
        },
    )
    if failed:
        raise RuntimeError(f"{failed} routes produced no valid causal point snapshot")


if __name__ == "__main__":
    main()
