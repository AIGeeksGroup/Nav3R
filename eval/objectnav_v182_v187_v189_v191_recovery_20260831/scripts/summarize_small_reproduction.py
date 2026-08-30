#!/usr/bin/env python3
"""Summarize and strictly validate a small real Habitat reproduction run.

This is an execution/provenance smoke check, not an efficacy test.  Success is
therefore based on complete paired records, frozen policy/control provenance,
and passed chain/video audits; navigation metrics are reported but are never a
pass/fail threshold at this sample size.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import statistics
from typing import Any


METRICS = (
    "success_010m",
    "spl_010m",
    "success_025m",
    "spl_025m",
    "soft_spl",
    "final_dtg_m",
    "path_length_m",
    "steps",
)


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl_tree(root: Path) -> tuple[list[Path], list[dict[str, Any]]]:
    files = sorted(root.rglob("records_*.jsonl"))
    rows: list[dict[str, Any]] = []
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return files, rows


def mean_or_none(rows: list[dict[str, Any]], key: str) -> float | None:
    values = [float(row[key]) for row in rows if row.get(key) is not None]
    return statistics.fmean(values) if values else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--condition", action="append", required=True)
    parser.add_argument("--expected-episodes", type=int, required=True)
    parser.add_argument("--expected-adapter-sha256")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    conditions: dict[str, Any] = {}
    failures: list[str] = []
    reference_identities: set[str] | None = None

    for condition in args.condition:
        condition_root = args.root / condition
        files, rows = read_jsonl_tree(condition_root)
        identities = {str(row.get("identity_sha256")) for row in rows}
        policies = sorted({str(row.get("policy")) for row in rows})
        controls = sorted({str(row.get("point_control_mode")) for row in rows})
        adapter_hashes = sorted(
            {
                str(row.get("point_adapter_checkpoint_sha256"))
                for row in rows
                if row.get("point_adapter_checkpoint_sha256") is not None
            }
        )
        video_files = sorted(condition_root.rglob("*.mp4"))
        chain_path = args.root / f"{condition}_chain_audit.json"
        video_path = args.root / f"{condition}_video_audit.json"
        chain = read_json(chain_path) if chain_path.is_file() else None
        video = read_json(video_path) if video_path.is_file() else None

        if len(rows) != args.expected_episodes:
            failures.append(
                f"{condition}: record rows {len(rows)} != {args.expected_episodes}"
            )
        if len(identities) != args.expected_episodes:
            failures.append(
                f"{condition}: unique identities {len(identities)} != {args.expected_episodes}"
            )
        if any(row.get("status") != "complete" for row in rows):
            failures.append(f"{condition}: at least one record is not complete")
        if len(video_files) != args.expected_episodes:
            failures.append(
                f"{condition}: videos {len(video_files)} != {args.expected_episodes}"
            )
        if not chain or chain.get("status") != "passed":
            failures.append(f"{condition}: chain audit did not pass")
        if not video or video.get("status") != "passed":
            failures.append(f"{condition}: video audit did not pass")
        if condition == "baseline":
            if policies != ["mtu3d_baseline"]:
                failures.append(f"{condition}: unexpected policies {policies}")
            if adapter_hashes:
                failures.append(f"{condition}: point adapter unexpectedly loaded")
        elif args.expected_adapter_sha256 and adapter_hashes != [args.expected_adapter_sha256]:
            failures.append(
                f"{condition}: adapter hashes {adapter_hashes} do not match expected"
            )

        if reference_identities is None:
            reference_identities = identities
        elif identities != reference_identities:
            failures.append(f"{condition}: paired identities differ from first condition")

        conditions[condition] = {
            "record_files": [str(path) for path in files],
            "episode_count": len(rows),
            "unique_identity_count": len(identities),
            "identity_sha256": sorted(identities),
            "policies": policies,
            "point_control_modes": controls,
            "point_adapter_checkpoint_sha256": adapter_hashes,
            "video_count": len(video_files),
            "video_files": [str(path) for path in video_files],
            "chain_audit_status": None if chain is None else chain.get("status"),
            "video_audit_status": None if video is None else video.get("status"),
            "metrics": {key: mean_or_none(rows, key) for key in METRICS},
            "episodes": [
                {
                    "scene_id": row.get("scene_id"),
                    "episode_id": row.get("episode_id"),
                    "episode_index": row.get("episode_index"),
                    "object_category": row.get("object_category"),
                    "identity_sha256": row.get("identity_sha256"),
                    **{key: row.get(key) for key in METRICS},
                }
                for row in rows
            ],
        }

    payload = {
        "schema": "nav3r-v182-v191-small-real-reproduction-summary/v1",
        "version": args.version,
        "purpose": "real_habitat_execution_and_provenance_smoke_not_efficacy_evidence",
        "expected_episodes_per_condition": args.expected_episodes,
        "expected_adapter_sha256": args.expected_adapter_sha256,
        "conditions": conditions,
        "passed": not failures,
        "failures": failures,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit("; ".join(failures))


if __name__ == "__main__":
    main()
