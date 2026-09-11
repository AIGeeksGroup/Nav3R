#!/usr/bin/env python3
"""Pin and download the public SigLIP vision tower required by CorrectNav."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="google/siglip-so400m-patch14-384")
    parser.add_argument("--revision", default="main")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    info = HfApi().model_info(args.repo_id, revision=args.revision, files_metadata=True)
    resolved_revision = str(info.sha)
    output = Path(
        snapshot_download(
            repo_id=args.repo_id,
            revision=resolved_revision,
            local_dir=args.output,
            max_workers=4,
        )
    )
    files = sorted(path for path in output.rglob("*") if path.is_file() and ".cache" not in path.parts)
    names = {path.relative_to(output).as_posix() for path in files}
    required = {"config.json", "preprocessor_config.json"}
    missing = sorted(required - names)
    weight_files = sorted(name for name in names if name.endswith((".safetensors", ".bin")))
    if missing or not weight_files:
        raise RuntimeError(f"incomplete SigLIP snapshot; missing={missing}, weight_files={weight_files}")
    payload = {
        "schema": "nav3r-correctnav-siglip-manifest/v1",
        "status": "complete",
        "source": f"https://huggingface.co/{args.repo_id}",
        "repo_id": args.repo_id,
        "requested_revision": args.revision,
        "resolved_revision": resolved_revision,
        "path": str(output.resolve()),
        "file_count": len(files),
        "total_bytes": sum(path.stat().st_size for path in files),
        "files": [
            {
                "name": path.relative_to(output).as_posix(),
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
            for path in files
        ],
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    atomic_json(args.manifest, payload)
    print(json.dumps({key: payload[key] for key in ("status", "repo_id", "resolved_revision", "path", "total_bytes")}, indent=2))


if __name__ == "__main__":
    main()
