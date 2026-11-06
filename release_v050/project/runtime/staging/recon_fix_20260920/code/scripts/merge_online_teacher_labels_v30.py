#!/usr/bin/env python3
"""Merge sharded online teachers only after complete, paired rollout checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_jsonl(paths: Iterable[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError as error:
                    raise ValueError(f"invalid JSON at {path}:{line_number}") from error
    return rows


def selection_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    for key in ("selected", "episodes", "selection"):
        rows = payload.get(key)
        if isinstance(rows, list):
            return rows
    raise ValueError("selection file has no episode list")


def unique_by_identity(
    rows: Iterable[dict[str, Any]], *, identity_key: str, kind: str
) -> dict[str, dict[str, Any]]:
    output: dict[str, dict[str, Any]] = {}
    for row in rows:
        identity = str(row.get(identity_key, ""))
        if len(identity) != 64:
            raise ValueError(f"{kind} has an invalid {identity_key}")
        previous = output.get(identity)
        if previous is not None and previous != row:
            raise ValueError(f"conflicting duplicate {kind} identity {identity}")
        output[identity] = row
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--label", type=Path, action="append", required=True)
    parser.add_argument("--expected-episode-count", type=int, required=True)
    parser.add_argument("--expected-teacher-schema", required=True)
    parser.add_argument("--expected-task", choices=("objectnav", "vlnce"), required=True)
    parser.add_argument(
        "--expected-rollout-policy",
        choices=(
            "frozen_mtu3d_baseline",
            "frozen_mtu3d_plus_shared_point_free_task_adapter",
            "frozen_v171_point_policy",
            "frozen_v175_bounded_source_policy",
        ),
        default="frozen_mtu3d_baseline",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    if args.expected_episode_count < 1:
        raise ValueError("expected episode count must be positive")
    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    selected = selection_rows(selection_payload)
    selection = unique_by_identity(
        selected, identity_key="identity_sha256", kind="selection"
    )
    if len(selection) != args.expected_episode_count:
        raise ValueError(
            f"selection count {len(selection)} != {args.expected_episode_count}"
        )

    raw_records = read_jsonl(args.record)
    for record in raw_records:
        if record.get("status") != "complete":
            raise ValueError("record set contains an incomplete rollout")
        if record.get("task") != args.expected_task:
            raise ValueError("record task mismatch")
        expected_record_policy = (
            "nav3r_zplusm_mtu3d"
            if args.expected_rollout_policy
            in {"frozen_v171_point_policy", "frozen_v175_bounded_source_policy"}
            else "mtu3d_baseline"
        )
        if record.get("policy") != expected_record_policy:
            raise ValueError("training rollout policy mismatch")
        if record.get("official_goal_coordinates_passed_to_policy"):
            raise ValueError("official goal coordinates leaked into the rollout policy")
        if record.get("official_goal_coordinates_passed_to_low_level_controller"):
            raise ValueError("official goal coordinates leaked into the low-level controller")
        if not record.get("initial_scan_consumes_step_budget"):
            raise ValueError("initial scan was not counted in the action budget")
        if record.get("initial_scan_uses_goal_category"):
            raise ValueError("initial scan used the goal category")
        if record.get("initial_scan_uses_goal_coordinates"):
            raise ValueError("initial scan used goal coordinates")
    records = unique_by_identity(
        raw_records, identity_key="identity_sha256", kind="record"
    )
    if set(records) != set(selection):
        raise ValueError(
            "complete rollout identities do not exactly equal the selected episodes: "
            f"missing={sorted(set(selection) - set(records))}, "
            f"extra={sorted(set(records) - set(selection))}"
        )

    labels = read_jsonl(args.label)
    seen_decisions: set[tuple[str, int]] = set()
    for row in labels:
        if row.get("schema") != args.expected_teacher_schema:
            raise ValueError("teacher schema mismatch")
        identity = str(row.get("episode_identity_sha256", ""))
        decision_index = int(row.get("decision_index", -1))
        key = (identity, decision_index)
        if identity not in records:
            raise ValueError("teacher identity has no complete selected rollout")
        if key in seen_decisions:
            raise ValueError(f"duplicate teacher decision {key}")
        seen_decisions.add(key)
        if row.get("split") != "train":
            raise ValueError("teacher row does not come from the train split")
        if row.get("rollout_policy") != args.expected_rollout_policy:
            raise ValueError("teacher rollout policy mismatch")
        if not row.get("computed_after_policy_decision") or row.get(
            "used_to_control_rollout"
        ):
            raise ValueError("teacher is not causally isolated from its rollout")
        for leakage_key in (
            "teacher_coordinates_used_for_control",
            "teacher_coordinates_in_label_artifact",
            "goal_coordinates_in_training_cache",
        ):
            if row.get(leakage_key):
                raise ValueError(f"teacher leakage flag is true: {leakage_key}")

    selection_order = {
        identity: index for index, identity in enumerate(selection.keys())
    }
    labels.sort(
        key=lambda row: (
            selection_order[str(row["episode_identity_sha256"])],
            int(row["decision_index"]),
        )
    )
    rendered = "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in labels
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered, encoding="utf-8")

    episode_teacher_counts = Counter(
        str(row["episode_identity_sha256"]) for row in labels
    )
    report = {
        "schema": "nav3r-online-teacher-merge/v30",
        "status": "pass",
        "task": args.expected_task,
        "teacher_schema": args.expected_teacher_schema,
        "rollout_policy": args.expected_rollout_policy,
        "selection": {
            "path": str(args.selection.resolve()),
            "sha256": sha256_file(args.selection.resolve()),
            "episode_count": len(selection),
        },
        "record_sources": [
            {"path": str(path.resolve()), "sha256": sha256_file(path.resolve())}
            for path in args.record
        ],
        "label_sources": [
            {"path": str(path.resolve()), "sha256": sha256_file(path.resolve())}
            for path in args.label
        ],
        "output": {
            "path": str(args.output.resolve()),
            "sha256": sha256_file(args.output.resolve()),
        },
        "complete_episode_count": len(records),
        "teacher_decision_count": len(labels),
        "episodes_with_teacher_count": len(episode_teacher_counts),
        "episodes_without_reachable_teacher_count": len(records)
        - len(episode_teacher_counts),
        "teacher_decisions_per_episode": {
            "minimum_over_all_episodes": min(
                (episode_teacher_counts.get(identity, 0) for identity in records),
                default=0,
            ),
            "maximum": max(episode_teacher_counts.values(), default=0),
        },
        "class_counts": dict(
            sorted(Counter(int(row["decision_label"]) for row in labels).items())
        ),
        "scene_count": len({str(record["scene_id"]) for record in records.values()}),
        "selection_record_identity_exact_match": True,
        "duplicate_teacher_decision_count": 0,
        "goal_coordinates_in_cache_or_labels": False,
        "teacher_used_to_control_rollout": False,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
