#!/usr/bin/env python3
"""Fail-closed summaries for one or more paired VLN-CE result groups."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any


METRICS = (
    "success",
    "spl",
    "soft_spl",
    "oracle_success",
    "ndtw",
    "sdtw",
    "final_dtg_m",
    "path_length_m",
    "steps",
    "collision_per_action_rate",
)
IDENTITY_FIELDS = (
    "identity_sha256",
    "scene_id",
    "episode_id",
    "episode_index",
)


def _named_path(text: str) -> tuple[str, Path]:
    if "=" not in text:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    name, raw_path = text.split("=", 1)
    if not name or not raw_path:
        raise argparse.ArgumentTypeError("expected NAME=PATH")
    return name, Path(raw_path)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _record_paths(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        records = sorted(path.glob("records_*.jsonl"))
        if records:
            return records
    raise FileNotFoundError(f"no result JSONL found at {path}")


def _metric(record: dict[str, Any], key: str) -> float:
    value = record.get(key)
    if value is None:
        raise ValueError(f"record {record.get('identity_sha256')} lacks {key}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"record {record.get('identity_sha256')} has non-finite {key}")
    return number


def _load(paths: list[Path]) -> tuple[dict[str, dict[str, Any]], list[dict[str, str]]]:
    records: dict[str, dict[str, Any]] = {}
    sources: list[dict[str, str]] = []
    for requested in paths:
        for path in _record_paths(requested):
            sources.append({"path": str(path.resolve()), "sha256": _sha256(path)})
            for line_number, raw_line in enumerate(
                path.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not raw_line.strip():
                    continue
                record = json.loads(raw_line)
                if record.get("status") != "complete" or record.get("task") != "vlnce":
                    raise ValueError(f"not a complete VLN-CE record: {path}:{line_number}")
                identity = str(record.get("identity_sha256", ""))
                if len(identity) != 64:
                    raise ValueError(f"invalid identity: {path}:{line_number}")
                if identity in records:
                    old = records[identity]
                    comparable = IDENTITY_FIELDS + METRICS + ("stop_called", "collisions")
                    if any(old.get(key) != record.get(key) for key in comparable):
                        raise ValueError(f"conflicting duplicate identity {identity}")
                    continue
                records[identity] = record
    if not records:
        raise ValueError("result group is empty")
    return records, sources


def _summarize(records: dict[str, dict[str, Any]]) -> dict[str, Any]:
    materialized = list(records.values())
    output = {key: mean(_metric(record, key) for record in materialized) for key in METRICS}
    output.update(
        {
            "episode_count": len(materialized),
            "success_count": sum(int(bool(record["success"])) for record in materialized),
            "oracle_success_count": sum(
                int(bool(record["oracle_success"])) for record in materialized
            ),
            "stop_count": sum(int(bool(record["stop_called"])) for record in materialized),
            "collision_count": sum(int(record["collisions"]) for record in materialized),
            "scene_count": len({str(record["scene_id"]) for record in materialized}),
        }
    )
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--group", type=_named_path, action="append", required=True)
    parser.add_argument("--require-paired", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    grouped_paths: dict[str, list[Path]] = defaultdict(list)
    for name, path in args.group:
        grouped_paths[name].append(path)
    groups: dict[str, dict[str, dict[str, Any]]] = {}
    sources: dict[str, list[dict[str, str]]] = {}
    for name, paths in grouped_paths.items():
        groups[name], sources[name] = _load(paths)

    identity_sets = {name: set(records) for name, records in groups.items()}
    paired = len({frozenset(values) for values in identity_sets.values()}) == 1
    if args.require_paired and not paired:
        reference_name = next(iter(identity_sets))
        reference = identity_sets[reference_name]
        differences = {
            name: {
                "missing_vs_reference": sorted(reference - identities),
                "extra_vs_reference": sorted(identities - reference),
            }
            for name, identities in identity_sets.items()
            if identities != reference
        }
        raise ValueError(f"groups are not paired: {differences}")

    output = {
        "schema": "nav3r-vlnce-group-summary/v30",
        "paired_identity_sets": paired,
        "groups": {
            name: {
                "sources": sources[name],
                "summary": _summarize(records),
                "identity_sha256": sorted(records),
            }
            for name, records in groups.items()
        },
    }
    rendered = json.dumps(output, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")


if __name__ == "__main__":
    main()
