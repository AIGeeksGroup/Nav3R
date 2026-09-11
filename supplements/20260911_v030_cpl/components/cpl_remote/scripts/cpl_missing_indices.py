#!/usr/bin/env python3
"""Return the not-yet-complete indices for one pre-registered ObjectNav shard.

Only immutable episode identities and ``status == complete`` are consulted.
Navigation metrics are deliberately never read, so retry decisions cannot depend
on experimental outcomes.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_indices(specification: str, size: int) -> list[int]:
    indices: list[int] = []
    for part in specification.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"descending range: {token}")
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(token))
    if not indices:
        raise ValueError("empty index specification")
    if len(indices) != len(set(indices)):
        raise ValueError("duplicate requested index")
    if min(indices) < 0 or max(indices) >= size:
        raise ValueError("requested index outside selection")
    return indices


def compress(indices: list[int]) -> str:
    if not indices:
        return ""
    chunks: list[str] = []
    start = previous = indices[0]
    for index in indices[1:]:
        if index == previous + 1:
            previous = index
            continue
        chunks.append(str(start) if start == previous else f"{start}-{previous}")
        start = previous = index
    chunks.append(str(start) if start == previous else f"{start}-{previous}")
    return ",".join(chunks)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--condition-root", type=Path, required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    episodes = selection.get("episodes") or []
    requested = parse_indices(args.indices, len(episodes))
    identity_to_index: dict[str, int] = {}
    for index, episode in enumerate(episodes):
        identity = str(episode["identity_sha256"])
        if identity in identity_to_index:
            raise RuntimeError(f"duplicate identity in selection: {identity}")
        identity_to_index[identity] = index

    complete_counts: dict[str, int] = {}
    record_files = sorted(args.condition_root.rglob("records_*.jsonl")) \
        if args.condition_root.exists() else []
    for path in record_files:
        for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            row = json.loads(line)
            identity = str(row.get("identity_sha256", ""))
            if identity not in identity_to_index:
                raise RuntimeError(f"unknown identity in {path}:{line_number}: {identity}")
            if row.get("status") == "complete":
                complete_counts[identity] = complete_counts.get(identity, 0) + 1

    duplicated = sorted(identity for identity, count in complete_counts.items() if count > 1)
    if duplicated:
        raise RuntimeError(f"duplicate complete identities: {duplicated[:5]}")

    completed = {
        identity_to_index[identity]
        for identity, count in complete_counts.items()
        if count == 1
    }
    missing = [index for index in requested if index not in completed]
    payload = {
        "schema": "nav3r-objectnav-cpl-episode-resume/v1",
        "requested_indices": requested,
        "requested_count": len(requested),
        "completed_indices": [index for index in requested if index in completed],
        "completed_count": sum(index in completed for index in requested),
        "missing_indices": missing,
        "missing_count": len(missing),
        "missing_specification": compress(missing),
        "record_file_count": len(record_files),
        "selection_fields_read": ["episodes[].identity_sha256"],
        "record_fields_read": ["identity_sha256", "status"],
        "navigation_metrics_read_or_used": False,
    }
    if args.summary:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        args.summary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    print(payload["missing_specification"])


if __name__ == "__main__":
    main()
