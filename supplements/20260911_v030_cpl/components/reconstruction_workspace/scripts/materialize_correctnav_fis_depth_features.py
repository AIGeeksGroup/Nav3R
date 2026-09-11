#!/usr/bin/env python3
"""Materialize frozen DD-PPO spatial depth tokens for R2R FIS trajectories.

Media stay in the remote cache.  Routes shared by R2R's three instructions are
encoded once and referenced from instruction-specific episode roots.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from nav3r_fis.depth_features import (
    load_vln_resnet_depth_encoder,
    metric_depth_to_encoder_batch,
)


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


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


def link_episode_artifacts(
    records: list[dict[str, Any]], shared_file: Path, shared_manifest: Path
) -> None:
    for record in records:
        episode_root = Path(record["cache_paths"]["episode_root"])
        target = Path(record["cache_paths"]["depth_tokens"])
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists():
            if not target.samefile(shared_file):
                raise FileExistsError(f"refusing to replace non-shared depth cache: {target}")
        else:
            os.link(shared_file, target)
        atomic_json(
            episode_root / "features" / "depth_route.json",
            {
                "schema": "nav3r-correctnav-fis-depth-route-ref/v1",
                "status": "complete",
                "sample_identity_sha256": record["sample_identity_sha256"],
                "split": record["split"],
                "shared_depth_tokens": str(shared_file),
                "shared_manifest": str(shared_manifest),
            },
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--index-jsonl", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val_seen"), required=True)
    parser.add_argument("--shared-root", type=Path, required=True)
    parser.add_argument("--vlnce-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--depth-max-m", type=float, default=5.0)
    parser.add_argument("--encoder-input-size", type=int, default=256)
    parser.add_argument("--result-json", type=Path, required=True)
    args = parser.parse_args()
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("invalid shard configuration")
    if file_sha(args.checkpoint) != args.expected_checkpoint_sha256:
        raise RuntimeError("DD-PPO depth checkpoint SHA256 mismatch")

    import torch
    import torch.nn.functional as F
    from gym import spaces

    VlnResnetDepthEncoder = load_vln_resnet_depth_encoder(args.vlnce_root)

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
    if not groups:
        raise RuntimeError("depth shard selected no routes")

    observation_space = spaces.Dict(
        {
            "depth": spaces.Box(
                low=0.0,
                high=1.0,
                shape=(args.encoder_input_size, args.encoder_input_size, 1),
                dtype=np.float32,
            )
        }
    )
    wrapper = VlnResnetDepthEncoder(
        observation_space=observation_space,
        checkpoint=str(args.checkpoint),
        backbone="resnet50",
        trainable=False,
        spatial_output=True,
    ).to("cuda:0").eval()
    encoder = wrapper.visual_encoder
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    digest_before = parameter_digest(encoder)
    completed = skipped = frames_total = 0
    route_rows = []

    with torch.inference_mode():
        for route, route_records in sorted(groups.items()):
            scene = Path(route_records[0]["scene_id"]).stem
            shared_dir = args.shared_root / args.split / scene / route / "depth"
            output = shared_dir / "depth_tokens.pt"
            manifest_path = shared_dir / "manifest.json"
            if output.is_file() and manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if manifest.get("status") == "complete" and manifest.get("route_identity_sha256") == route:
                    link_episode_artifacts(route_records, output, manifest_path)
                    skipped += 1
                    frames_total += int(manifest["frame_count"])
                    route_rows.append({"route": route, "state": "already_complete"})
                    continue

            representative = Path(route_records[0]["cache_paths"]["episode_root"])
            trajectory_path = representative / "trajectory.json"
            if not trajectory_path.is_file():
                raise FileNotFoundError(trajectory_path)
            trajectory = json.loads(trajectory_path.read_text(encoding="utf-8"))
            if trajectory.get("status") != "complete":
                raise RuntimeError(f"incomplete RGB-D trajectory: {trajectory_path}")
            frame_count = int(trajectory["frame_count"])
            depth_paths = [representative / "depth" / f"{index:05d}.npz" for index in range(frame_count)]
            if any(not path.is_file() for path in depth_paths):
                raise FileNotFoundError(f"missing depth frame under {representative}")
            all_tokens = []
            all_valid = []
            for start in range(0, frame_count, args.batch_size):
                arrays = []
                for path in depth_paths[start : start + args.batch_size]:
                    with np.load(path, allow_pickle=False) as payload:
                        depth = np.asarray(payload["depth_m"], dtype=np.float32)
                    arrays.append(depth)
                depth_batch, valid_batch = metric_depth_to_encoder_batch(
                    np.stack(arrays),
                    depth_max_m=args.depth_max_m,
                    encoder_input_size=args.encoder_input_size,
                    torch=torch,
                    device="cuda:0",
                )
                encoded = encoder({"depth": depth_batch})
                batch, channels, height, width = encoded.shape
                token_batch = encoded.permute(0, 2, 3, 1).reshape(batch, height * width, channels)
                valid_batch = F.adaptive_max_pool2d(valid_batch.float(), (height, width)).bool()
                valid_batch = valid_batch.flatten(1)
                all_tokens.append(token_batch.cpu().to(torch.float16))
                all_valid.append(valid_batch.cpu())
            tokens = torch.cat(all_tokens, dim=0)
            valid_mask = torch.cat(all_valid, dim=0)
            atomic_torch_save(
                output,
                {
                    "schema": "nav3r-correctnav-fis-depth-tokens/v1",
                    "route_identity_sha256": route,
                    "split": args.split,
                    "tokens": tokens,
                    "valid_mask": valid_mask,
                    "depth_normalization": f"metric_depth_m/{args.depth_max_m}",
                    "source_sensor_size": list(np.asarray(arrays[0]).shape),
                    "encoder_input_size": args.encoder_input_size,
                },
                torch,
            )
            atomic_json(
                manifest_path,
                {
                    "schema": "nav3r-correctnav-fis-depth-cache/v1",
                    "status": "complete",
                    "route_identity_sha256": route,
                    "split": args.split,
                    "frame_count": frame_count,
                    "token_shape": list(tokens.shape),
                    "checkpoint": str(args.checkpoint.resolve()),
                    "checkpoint_sha256": args.expected_checkpoint_sha256,
                    "encoder_parameter_sha256": digest_before,
                    "encoder_frozen": True,
                    "encoder_input_size": args.encoder_input_size,
                    "source_trajectory": str(trajectory_path),
                    "output": str(output),
                },
            )
            link_episode_artifacts(route_records, output, manifest_path)
            completed += 1
            frames_total += frame_count
            route_rows.append({"route": route, "state": "materialized", "frames": frame_count})
            print(json.dumps(route_rows[-1]), flush=True)

    digest_after = parameter_digest(encoder)
    if digest_after != digest_before:
        raise RuntimeError("frozen DD-PPO encoder changed during materialization")
    atomic_json(
        args.result_json,
        {
            "schema": "nav3r-correctnav-fis-depth-materialization-result/v1",
            "status": "complete",
            "split": args.split,
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "shard_scenes": sorted(shard_scenes),
            "route_count": len(groups),
            "materialized_routes": completed,
            "already_complete_routes": skipped,
            "frame_count": frames_total,
            "encoder_input_size": args.encoder_input_size,
            "encoder_output_shape": list(encoder.output_shape),
            "encoder_parameter_sha256_before": digest_before,
            "encoder_parameter_sha256_after": digest_after,
            "frozen_bitwise_unchanged": True,
            "routes": route_rows,
        },
    )


if __name__ == "__main__":
    main()
