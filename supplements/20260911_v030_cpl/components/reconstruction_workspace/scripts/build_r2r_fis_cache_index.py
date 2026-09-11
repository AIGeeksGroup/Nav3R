#!/usr/bin/env python3
"""Build the immutable R2R episode index for CorrectNav Fast-in-Slow caches.

This CPU-only step does not render MP3D media. It fixes sample identities,
split ownership and output locations before any GPU cache materialization so
val_unseen can never enter training or checkpoint selection by accident.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def canonical_sha(payload: Any) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def file_sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_episodes(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    episodes = payload.get("episodes", payload)
    if not isinstance(episodes, list):
        raise TypeError(f"{path} does not contain an episode list")
    return episodes


def normalized_record(split: str, episode: dict[str, Any], cache_root: Path) -> dict[str, Any]:
    instruction = episode.get("instruction", {})
    identity_payload = {
        "split": split,
        "episode_id": str(episode["episode_id"]),
        "trajectory_id": str(episode.get("trajectory_id", "")),
        "scene_id": episode["scene_id"],
        "instruction": instruction.get("instruction_text", instruction.get("text", "")),
        "start_position": episode["start_position"],
        "start_rotation": episode["start_rotation"],
        "reference_path": episode.get("reference_path", []),
    }
    identity = canonical_sha(identity_payload)
    scene_name = Path(str(episode["scene_id"])).stem
    episode_root = cache_root / split / scene_name / identity
    return {
        "schema": "nav3r-r2r-fis-cache-record/v1",
        "sample_identity_sha256": identity,
        "split": split,
        "allowed_uses": {
            "gradient_update": split == "train",
            "checkpoint_selection": split == "val_seen",
            "formal_report_only": split == "val_unseen",
        },
        "episode_id": str(episode["episode_id"]),
        "trajectory_id": str(episode.get("trajectory_id", "")),
        "scene_id": episode["scene_id"],
        "instruction": identity_payload["instruction"],
        "start_position": episode["start_position"],
        "start_rotation": episode["start_rotation"],
        "goal_positions": [goal["position"] for goal in episode.get("goals", [])],
        "reference_path": episode.get("reference_path", []),
        "geodesic_distance": episode.get("info", {}).get("geodesic_distance"),
        "cache_paths": {
            "episode_root": str(episode_root),
            "trajectory_json": str(episode_root / "trajectory.json"),
            "rgb_root": str(episode_root / "rgb"),
            "depth_root": str(episode_root / "depth"),
            "pose_jsonl": str(episode_root / "poses.jsonl"),
            "point_package": str(episode_root / "zplusm" / "zplusm_scene_input.npz"),
            "ptv3_tokens": str(episode_root / "features" / "ptv3_tokens.pt"),
            "depth_tokens": str(episode_root / "features" / "depth_tokens.pt"),
            "correctnav_sample": str(episode_root / "correctnav_sample.json"),
        },
    }


def atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--r2r-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()

    splits = ("train", "val_seen", "val_unseen")
    all_identities: set[str] = set()
    split_summary: dict[str, Any] = {}
    args.output_root.mkdir(parents=True, exist_ok=True)
    for split in splits:
        source = args.r2r_root / split / f"{split}.json.gz"
        if not source.is_file():
            raise FileNotFoundError(source)
        records = [normalized_record(split, episode, args.cache_root) for episode in load_episodes(source)]
        identities = [record["sample_identity_sha256"] for record in records]
        if len(identities) != len(set(identities)):
            raise RuntimeError(f"duplicate identities in {split}")
        overlap = all_identities.intersection(identities)
        if overlap:
            raise RuntimeError(f"cross-split identity overlap in {split}: {sorted(overlap)[:3]}")
        all_identities.update(identities)
        index_path = args.output_root / f"{split}.jsonl"
        with index_path.open("w", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
        scene_counts = Counter(Path(record["scene_id"]).stem for record in records)
        split_summary[split] = {
            "source": str(source.resolve()),
            "source_sha256": file_sha(source),
            "index": str(index_path.resolve()),
            "index_sha256": file_sha(index_path),
            "episode_count": len(records),
            "scene_count": len(scene_counts),
            "scene_episode_counts": dict(sorted(scene_counts.items())),
        }

    manifest = {
        "schema": "nav3r-r2r-fis-cache-index-manifest/v1",
        "status": "complete",
        "created_at": datetime.now(timezone.utc).isoformat(),
        "r2r_root": str(args.r2r_root.resolve()),
        "cache_root": str(args.cache_root.resolve()),
        "feature_contract": {
            "rgb": "CorrectNav SigLIP image-processor frames in temporal order",
            "depth": "metric depth plus frozen DD-PPO ResNet50 features",
            "point": "canonical-reference zplusm package plus frozen Sonata/PTv3 tokens",
            "pose": "Habitat world camera-to-world pose and timestamp per action step",
            "labels": "oracle R2R discrete action chunks; Stop/Forward/Left/Right",
        },
        "split_policy": {
            "train": "gradient updates and train-only flywheel rollouts",
            "val_seen": "checkpoint/scheduler/safety-gate selection only",
            "val_unseen": "single frozen formal report only",
        },
        "identity_overlap_count": 0,
        "splits": split_summary,
    }
    atomic_json(args.output_root / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
