#!/usr/bin/env python3
"""Fail-closed preflight for all assets needed by the next FIS experiment."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--correctnav-checkpoint", type=Path, required=True)
    parser.add_argument("--depth-checkpoint", type=Path, required=True)
    parser.add_argument("--cache-index-manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    required_code = [
        args.project_root / "nav3r_fis/model/multimodal_projectors.py",
        args.project_root / "nav3r_fis/model/slow_memory.py",
        args.project_root / "nav3r_fis/model/fast_policy.py",
        args.project_root / "nav3r_fis/model/correctnav_fis.py",
        args.project_root / "nav3r_fis/data/multimodal_collator.py",
    ]
    required_model = [
        args.correctnav_checkpoint / "config.json",
        args.correctnav_checkpoint / "model.safetensors.index.json",
        args.depth_checkpoint,
        args.cache_index_manifest,
    ]
    missing = [str(path) for path in required_code + required_model if not path.is_file()]
    checkpoint_shards = sorted(args.correctnav_checkpoint.glob("model-*-of-*.safetensors"))
    if len(checkpoint_shards) != 4:
        missing.append(f"expected 4 CorrectNav shards, found {len(checkpoint_shards)}")
    payload = {
        "schema": "nav3r-correctnav-fis-input-preflight/v1",
        "status": "passed" if not missing else "blocked",
        "missing": missing,
        "code_sha256": {str(path): sha(path) for path in required_code if path.is_file()},
        "correctnav_checkpoint": str(args.correctnav_checkpoint),
        "correctnav_shards": [
            {"path": str(path), "bytes": path.stat().st_size, "sha256": sha(path)}
            for path in checkpoint_shards
        ],
        "depth_checkpoint": (
            {"path": str(args.depth_checkpoint), "bytes": args.depth_checkpoint.stat().st_size, "sha256": sha(args.depth_checkpoint)}
            if args.depth_checkpoint.is_file()
            else None
        ),
        "cache_index_manifest": (
            {"path": str(args.cache_index_manifest), "sha256": sha(args.cache_index_manifest)}
            if args.cache_index_manifest.is_file()
            else None
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    if missing:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
