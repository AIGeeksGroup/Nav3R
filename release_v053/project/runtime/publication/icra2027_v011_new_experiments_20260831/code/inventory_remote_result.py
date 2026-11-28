#!/usr/bin/env python3
"""Create a content-addressed inventory for a remote experiment result directory.

The script is intentionally stdlib-only so it can run in any of the frozen
remote environments.  It never edits the result directory: the JSON manifest
must be written outside (or alongside) the directory being inventoried.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def line_count(path: Path) -> int:
    count = 0
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            count += block.count(b"\n")
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expected-record-lines", type=int)
    parser.add_argument("--expected-video-count", type=int)
    parser.add_argument("--require-completed-at", action="store_true")
    args = parser.parse_args()

    root = args.root.resolve()
    if not root.is_dir():
        raise SystemExit(f"not a directory: {root}")
    output = args.output.resolve()
    if root == output or root in output.parents:
        raise SystemExit("--output must be outside --root to keep the inventory immutable")

    entries: list[dict[str, Any]] = []
    extension_counts: Counter[str] = Counter()
    total_bytes = 0
    record_lines = 0
    video_count = 0
    symlinks: list[dict[str, str]] = []
    for path in sorted(root.rglob("*"), key=lambda item: item.as_posix()):
        relative = path.relative_to(root).as_posix()
        if path.is_symlink():
            symlinks.append({"path": relative, "target": str(path.readlink())})
            continue
        if not path.is_file():
            continue
        size = path.stat().st_size
        suffix = path.suffix.lower() or "<none>"
        extension_counts[suffix] += 1
        total_bytes += size
        entry: dict[str, Any] = {
            "path": relative,
            "bytes": size,
            "sha256": sha256_file(path),
        }
        if path.match("records_*.jsonl"):
            rows = line_count(path)
            entry["jsonl_rows"] = rows
            record_lines += rows
        if suffix == ".mp4":
            video_count += 1
        entries.append(entry)

    gates = {
        "nonempty": bool(entries),
        "no_symlinks": not symlinks,
        "completed_at_present": (
            (root / "completed_at.txt").is_file()
            if args.require_completed_at
            else True
        ),
        "record_lines_exact": (
            record_lines == args.expected_record_lines
            if args.expected_record_lines is not None
            else True
        ),
        "video_count_exact": (
            video_count == args.expected_video_count
            if args.expected_video_count is not None
            else True
        ),
    }
    payload = {
        "schema": "nav3r-remote-result-content-inventory/v1",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "status": "passed" if all(gates.values()) else "failed",
        "gates": gates,
        "summary": {
            "file_count": len(entries),
            "total_bytes": total_bytes,
            "record_jsonl_rows": record_lines,
            "video_count": video_count,
            "extension_counts": dict(sorted(extension_counts.items())),
            "symlink_count": len(symlinks),
        },
        "symlinks": symlinks,
        "files": entries,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"status": payload["status"], **payload["summary"]}))
    if payload["status"] != "passed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
