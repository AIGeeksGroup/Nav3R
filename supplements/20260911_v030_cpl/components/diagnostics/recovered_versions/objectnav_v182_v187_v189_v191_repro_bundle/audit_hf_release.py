#!/usr/bin/env python3
"""Compare the remote Hugging Face tree with the remote-machine release stage."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi


def git_blob_sha1(path: Path) -> str:
    header = f"blob {path.stat().st_size}\0".encode("ascii")
    digest = hashlib.sha1(header)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_sha256s(path: Path) -> dict[str, str]:
    result: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, relpath = line.split(maxsplit=1)
        result[relpath.removeprefix("./")] = digest
    return result


def lfs_sha256(item: object) -> str | None:
    value = getattr(item, "lfs", None)
    if value is None:
        return None
    if isinstance(value, dict):
        return value.get("sha256")
    return getattr(value, "sha256", None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", default="AIGeeksGroup/Nav3R")
    parser.add_argument("--prefix", default="experiments/objectnav_v182_v187_v189_v191")
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    local_root = args.local_root.resolve()
    manifest = json.loads((local_root / "release_manifest.json").read_text(encoding="utf-8"))
    checksums = parse_sha256s(local_root / "SHA256SUMS")
    api = HfApi()
    info = api.repo_info(args.repo_id, repo_type="model", files_metadata=True)
    items = list(
        api.list_repo_tree(
            args.repo_id,
            path_in_repo=args.prefix,
            recursive=True,
            expand=True,
            repo_type="model",
        )
    )
    remote_files = {item.path: item for item in items if getattr(item, "size", None) is not None}
    local_files = {str(path.relative_to(local_root)).replace("\\", "/"): path for path in local_root.rglob("*") if path.is_file()}
    remote_relative = {
        path.removeprefix(args.prefix.rstrip("/") + "/"): item
        for path, item in remote_files.items()
    }

    errors: list[str] = []
    if set(remote_relative) != set(local_files):
        missing = sorted(set(local_files) - set(remote_relative))
        extra = sorted(set(remote_relative) - set(local_files))
        errors.append(f"path set mismatch: missing={missing[:20]} extra={extra[:20]}")

    lfs_verified = 0
    git_blob_verified = 0
    for relpath in sorted(set(remote_relative) & set(local_files)):
        item = remote_relative[relpath]
        local = local_files[relpath]
        if int(item.size) != local.stat().st_size:
            errors.append(f"size mismatch: {relpath}")
            continue
        lfs_hash = lfs_sha256(item)
        if lfs_hash is not None:
            expected = checksums.get(relpath)
            if expected is None or lfs_hash != expected:
                errors.append(f"LFS SHA mismatch: {relpath}")
            else:
                lfs_verified += 1
        else:
            actual = git_blob_sha1(local)
            if getattr(item, "blob_id", None) != actual:
                errors.append(f"git blob mismatch: {relpath}")
            else:
                git_blob_verified += 1

    counts = {
        "all_files": len(remote_relative),
        "all_videos": sum(path.endswith(".mp4") for path in remote_relative),
        "v187_videos": sum(path.startswith("v187_online66/") and path.endswith(".mp4") for path in remote_relative),
        "v189_videos": sum(path.startswith("v189_ablation66/") and path.endswith(".mp4") for path in remote_relative),
        "v191_videos": sum(path.startswith("v191_full386/") and path.endswith(".mp4") for path in remote_relative),
    }
    expected_counts = {
        "all_videos": manifest["hf_payload_expected_video_count"],
        "v187_videos": manifest["conditions"]["v187_main"]["videos"] + manifest["conditions"]["v187_coordinate"]["videos"],
        "v189_videos": manifest["conditions"]["v189_new_controls"]["videos"],
        "v191_videos": manifest["conditions"]["v191_fresh320"]["videos"],
    }
    for key, expected in expected_counts.items():
        if counts[key] != expected:
            errors.append(f"{key}: {counts[key]} != {expected}")

    weight_paths = {
        **{f"v182_offline/final_seed{seed}/best_adapter_v182.pt": digest for seed, digest in manifest["v182_final_adapter_sha256"].items()},
        **{f"v182_offline/source_seed{seed}/best_source_v182.pt": digest for seed, digest in manifest["v182_source_adapter_sha256"].items()},
        "v182_offline/task_adapter_v132/best_objectnav_task_adapter.pt": manifest["objectnav_v132_task_adapter_sha256"],
    }
    for relpath, expected in weight_paths.items():
        item = remote_relative.get(relpath)
        if item is None or lfs_sha256(item) != expected:
            errors.append(f"required weight missing or wrong: {relpath}")

    output = {
        "schema": "nav3r-objectnav-v182-v187-v189-v191-hf-online-audit/v1",
        "repo_id": args.repo_id,
        "revision": getattr(info, "sha", None),
        "private": getattr(info, "private", None),
        "gated": getattr(info, "gated", None),
        "prefix": args.prefix,
        "counts": counts,
        "total_bytes": sum(int(item.size) for item in remote_relative.values()),
        "lfs_verified": lfs_verified,
        "git_blob_verified": git_blob_verified,
        "errors": errors,
        "passed": not errors,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, ensure_ascii=False, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
