#!/usr/bin/env python3
"""Merge and validate scene-sharded ObjectNav v86 relabel outputs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-labels", type=Path, required=True)
    parser.add_argument("--shard-root", type=Path, required=True)
    parser.add_argument("--shard-count", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def identity(row: dict[str, Any]) -> tuple[str, int]:
    return str(row["episode_identity_sha256"]), int(row["decision_index"])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.shard_count < 1:
        raise ValueError("shard count must be positive")
    source = read_jsonl(args.source_labels.resolve())
    source_ids = {identity(row) for row in source}
    if len(source_ids) != len(source):
        raise RuntimeError("source labels contain duplicate decisions")
    rows: list[dict[str, Any]] = []
    reports = []
    for index in range(args.shard_count):
        label_path = args.shard_root / f"shard{index}" / "labels.jsonl"
        report_path = args.shard_root / f"shard{index}" / "report.json"
        if not label_path.is_file() or not report_path.is_file():
            raise FileNotFoundError(f"missing relabel shard {index}")
        report = json.loads(report_path.read_text(encoding="utf-8"))
        if report.get("status") != "pass" or int(
            report.get("scene_shard_index", -1)
        ) != index:
            raise RuntimeError(f"relabel shard {index} did not pass")
        reports.append(report)
        rows.extend(read_jsonl(label_path))
    rows.sort(
        key=lambda row: (
            str(row["scene_id"]),
            str(row["episode_identity_sha256"]),
            int(row["decision_index"]),
        )
    )
    merged_ids = {identity(row) for row in rows}
    if len(merged_ids) != len(rows) or merged_ids != source_ids:
        raise RuntimeError("merged v86 decisions do not exactly cover source labels")
    if any(
        row.get("schema") != "nav3r-objectnav-training-teacher/v86"
        or not row.get("target_candidate_indices")
        or int(row["target_candidate_index"])
        != int(row["target_candidate_indices"][0])
        or int(row["target_positive_count"])
        != len(row["target_candidate_indices"])
        for row in rows
    ):
        raise RuntimeError("merged v86 label invariants failed")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    object_rows = [row for row in rows if int(row["decision_label"]) == 1]
    report = {
        "schema": "nav3r-objectnav-multi-positive-merge/v86",
        "status": "pass",
        "shard_count": args.shard_count,
        "source_row_count": len(source),
        "merged_row_count": len(rows),
        "scene_count": len({str(row["scene_id"]) for row in rows}),
        "object_row_count": len(object_rows),
        "frontier_row_count": len(rows) - len(object_rows),
        "object_positive_count_mean": sum(
            int(row["target_positive_count"]) for row in object_rows
        )
        / len(object_rows),
        "object_rows_with_multiple_positives": sum(
            int(row["target_positive_count"] > 1) for row in object_rows
        ),
        "legacy_nearest_target_exact_count": sum(
            int(report["legacy_nearest_target_exact_count"]) for report in reports
        ),
        "source_labels_sha256": sha256(args.source_labels),
        "merged_labels_sha256": sha256(args.output),
        "goal_coordinates_written_to_label": False,
        "goal_coordinates_written_to_cache": False,
        "rollout_changed": False,
    }
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
