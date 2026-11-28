#!/usr/bin/env python3
"""Build a fail-closed, de-duplicated v26 label manifest.

Raw online collection is append-only.  If an episode is retried after a
runtime failure, its early teacher rows may therefore occur more than once.
This utility admits labels only for episodes with a complete record, requires
the completed identities to match the frozen selection exactly, and rejects
conflicting duplicate decision rows.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            rows.extend(json.loads(line) for line in stream if line.strip())
    return rows


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_row(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = [str(row["identity_sha256"]) for row in selection["episodes"]]
    if len(selected) != len(set(selected)):
        raise RuntimeError("frozen selection contains duplicate identities")

    records = read_jsonl(path.resolve() for path in args.record)
    complete_records: dict[str, dict[str, Any]] = {}
    for record in records:
        if record.get("status") != "complete":
            continue
        identity = str(record["identity_sha256"])
        previous = complete_records.get(identity)
        if previous is not None and canonical_row(previous) != canonical_row(record):
            raise RuntimeError(f"conflicting complete records for {identity}")
        complete_records[identity] = record

    selected_set = set(selected)
    completed_set = set(complete_records)
    if completed_set != selected_set:
        raise RuntimeError(
            "completed identities do not exactly match frozen selection: "
            f"missing={sorted(selected_set - completed_set)}, "
            f"extra={sorted(completed_set - selected_set)}"
        )

    raw_labels = read_jsonl(path.resolve() for path in args.label)
    unique: dict[tuple[str, int], dict[str, Any]] = {}
    duplicate_count = 0
    incomplete_filtered = 0
    stale_retry_filtered = 0
    observed_cache_sha: dict[Path, str] = {}
    for row in raw_labels:
        if row.get("schema") not in {
            "nav3r-objectnav-training-teacher/v26",
            "nav3r-vlnce-training-teacher/v30",
        }:
            raise RuntimeError("unexpected label schema")
        identity = str(row["episode_identity_sha256"])
        if identity not in completed_set:
            incomplete_filtered += 1
            continue
        cache_path = Path(str(row["training_cache_path"])).resolve()
        if not cache_path.is_file():
            raise FileNotFoundError(cache_path)
        current_sha = observed_cache_sha.get(cache_path)
        if current_sha is None:
            current_sha = sha256_file(cache_path)
            observed_cache_sha[cache_path] = current_sha
        if current_sha != str(row["training_cache_sha256"]):
            # Append-only retry logs can retain a row for a cache file that a
            # deterministic re-run subsequently replaced.  Such a row is not
            # silently selected: it is explicitly classified as stale and
            # excluded using the content hash of the current cache artifact.
            stale_retry_filtered += 1
            continue
        key = (identity, int(row["decision_index"]))
        previous = unique.get(key)
        if previous is not None:
            if canonical_row(previous) != canonical_row(row):
                raise RuntimeError(f"conflicting duplicate teacher row: {key}")
            duplicate_count += 1
            continue
        unique[key] = row

    order = {identity: index for index, identity in enumerate(selected)}
    rows = sorted(
        unique.values(),
        key=lambda row: (
            order[str(row["episode_identity_sha256"])],
            int(row["decision_index"]),
        ),
    )
    if not rows:
        raise RuntimeError("no complete teacher labels")
    teacher_schemas = sorted({str(row["schema"]) for row in rows})
    if len(teacher_schemas) != 1:
        raise RuntimeError(f"mixed task teacher schemas: {teacher_schemas}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")

    labelled_identities = {str(row["episode_identity_sha256"]) for row in rows}
    report = {
        "schema": "nav3r-complete-online-candidate-label-manifest/v26",
        "status": "pass",
        "teacher_schema": teacher_schemas[0],
        "selection_path": str(args.selection.resolve()),
        "selection_sha256": sha256_file(args.selection.resolve()),
        "selected_episode_count": len(selected),
        "complete_record_count": len(complete_records),
        "raw_label_count": len(raw_labels),
        "complete_unique_label_count": len(rows),
        "labelled_complete_episode_count": len(labelled_identities),
        "duplicate_label_count_removed": duplicate_count,
        "incomplete_label_count_filtered": incomplete_filtered,
        "stale_retry_label_count_filtered": stale_retry_filtered,
        "output_path": str(args.output.resolve()),
        "output_sha256": sha256_file(args.output.resolve()),
        "record_files": [str(path.resolve()) for path in args.record],
        "label_files": [str(path.resolve()) for path in args.label],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
