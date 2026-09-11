#!/usr/bin/env python3
"""Audit an incomplete E2 run and its isolated failure-identity reproduction.

This script intentionally does not compute navigation efficacy from an
incomplete panel.  It only establishes completeness, identifies the first
missing frozen selection row, and checks whether the same identity can reach
the first online decision in clean, isolated processes under both schedules.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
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
    for path in sorted(paths):
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                row["_source_file"] = str(path)
                row["_source_line"] = line_number
                rows.append(row)
    return rows


def identity(row: dict[str, Any]) -> str:
    return str(row.get("identity_sha256") or row.get("episode_identity_sha256") or "")


def zplusm_runtime(update: Any) -> dict[str, Any]:
    if not isinstance(update, dict):
        return {}
    value = update.get("zplusm_runtime")
    return value if isinstance(value, dict) else {}


def first_present(mapping: dict[str, Any], names: Iterable[str]) -> Any:
    for name in names:
        if name in mapping and mapping[name] is not None:
            return mapping[name]
    return None


def trusted_voxel_sequence(row: dict[str, Any]) -> list[int]:
    values: list[int] = []
    for action in row.get("action_trace") or []:
        if not isinstance(action, dict):
            continue
        update = action.get("scan_update") or action.get("navigation_point_update")
        runtime = zplusm_runtime(update)
        value = first_present(
            runtime,
            (
                "ptv3_trusted_voxels",
                "trusted_voxels",
                "output_voxels",
                "candidate_ptv3_trusted_voxels",
            ),
        )
        if value is not None:
            values.append(int(value))
    return values


def diagnostic_arm(row: dict[str, Any], *, expected_identity: str) -> dict[str, Any]:
    navigation_actions = [
        action
        for action in (row.get("action_trace") or [])
        if isinstance(action, dict) and action.get("phase") == "navigation"
    ]
    return {
        "status": row.get("status"),
        "identity_sha256": identity(row),
        "identity_matches": identity(row) == expected_identity,
        "scene_id": row.get("scene_id"),
        "episode_id": row.get("episode_id"),
        "object_category": row.get("object_category"),
        "schedule": row.get("zplusm_navigation_update_schedule"),
        "steps": row.get("steps"),
        "decision_count": row.get("decision_count"),
        "initial_scan_geometry_update_requests": row.get(
            "initial_scan_geometry_update_requests"
        ),
        "initial_scan_successful_point_updates": row.get(
            "initial_scan_successful_point_updates"
        ),
        "initial_scan_successful_generic_point_updates": row.get(
            "initial_scan_successful_generic_point_updates"
        ),
        "initial_scan_rejected_point_updates": row.get(
            "initial_scan_rejected_point_updates"
        ),
        "initial_scan_skipped_point_updates": row.get(
            "initial_scan_skipped_point_updates"
        ),
        "first_navigation_action": (
            navigation_actions[0].get("action") if navigation_actions else None
        ),
        "reached_first_navigation_action": bool(navigation_actions),
        "trusted_voxel_sequence": trusted_voxel_sequence(row),
        "runtime_seconds": row.get("runtime_seconds"),
        "goal_coordinates_used": bool(
            row.get("official_goal_coordinates_passed_to_policy")
            or row.get("official_goal_coordinates_passed_to_low_level_controller")
        ),
        "record_file": row.get("_source_file"),
        "record_file_sha256": sha256_file(Path(str(row["_source_file"]))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--formal-root", type=Path, required=True)
    parser.add_argument("--diagnostic-root", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    episodes = selection_payload.get("episodes") or []
    expected = [str(item["identity_sha256"]) for item in episodes]
    expected_set = set(expected)
    if len(expected) != 66 or len(expected_set) != len(expected):
        raise RuntimeError("E2 selection must contain 66 unique identities")

    formal_files = sorted(args.formal_root.rglob("records_*.jsonl"))
    formal_rows = read_jsonl(formal_files)
    formal_complete = [row for row in formal_rows if row.get("status") == "complete"]
    complete_ids = [identity(row) for row in formal_complete]
    duplicate_ids = sorted({item for item in complete_ids if complete_ids.count(item) > 1})
    unexpected_ids = sorted(set(complete_ids) - expected_set)
    missing_indices = [index for index, item in enumerate(expected) if item not in set(complete_ids)]
    first_missing_index = missing_indices[0] if missing_indices else None
    first_missing = episodes[first_missing_index] if first_missing_index is not None else None

    log_files = sorted(args.formal_root.rglob("*.log"))
    logs = "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in log_files)
    worker_error_match = re.search(
        r"RuntimeError: worker error: \{'type': 'error'.*?\}", logs
    )
    quality_gate_error = (
        "ZPlusM/PTv3 has no quality-gated point cache before a navigation decision: "
        "no accepted reconstruction"
    )

    videos = sorted(args.formal_root.rglob("*.mp4"))
    complete_prefixes = {item[:10] for item in complete_ids}
    videos_without_complete_record = [
        path
        for path in videos
        if not any(prefix in path.name for prefix in complete_prefixes)
    ]

    diagnostic_arms: dict[str, Any] = {}
    for arm in ("every_observation", "defer_commit_until_translation"):
        arm_files = sorted((args.diagnostic_root / arm).rglob("records_*.jsonl"))
        arm_rows = read_jsonl(arm_files)
        if len(arm_rows) != 1:
            raise RuntimeError(f"diagnostic arm {arm} has {len(arm_rows)} rows, expected 1")
        diagnostic_arms[arm] = diagnostic_arm(
            arm_rows[0], expected_identity=str(first_missing["identity_sha256"])
        )

    diagnostic_gates = {
        "both_arms_complete": all(
            value["status"] == "complete" for value in diagnostic_arms.values()
        ),
        "both_arms_exact_identity": all(
            value["identity_matches"] for value in diagnostic_arms.values()
        ),
        "both_arms_reach_first_navigation_action": all(
            value["reached_first_navigation_action"]
            for value in diagnostic_arms.values()
        ),
        "both_arms_11_of_11_initial_updates": all(
            value["initial_scan_geometry_update_requests"] == 11
            and value["initial_scan_successful_point_updates"] == 11
            and value["initial_scan_rejected_point_updates"] == 0
            and value["initial_scan_skipped_point_updates"] == 0
            for value in diagnostic_arms.values()
        ),
        "goal_coordinates_never_used": all(
            not value["goal_coordinates_used"] for value in diagnostic_arms.values()
        ),
        "diagnostic_completed_marker_present": (
            args.diagnostic_root / "completed_at.txt"
        ).is_file(),
    }

    formal_status = "failed_incomplete"
    formal_gates = {
        "selection_is_66_unique": len(expected) == len(expected_set) == 66,
        "records_are_unique_and_expected": not duplicate_ids and not unexpected_ids,
        "all_66_records_complete": len(formal_complete) == 66,
        "completed_marker_present": (args.formal_root / "completed_at.txt").is_file(),
        "quality_gate_failure_observed": quality_gate_error in logs,
    }
    if formal_gates["all_66_records_complete"] and formal_gates["completed_marker_present"]:
        formal_status = "complete"

    payload = {
        "schema": "nav3r-icra2027-v011-e2-runtime-failure-audit/v1",
        "formal_e2": {
            "status": formal_status,
            "root": str(args.formal_root.resolve()),
            "selection_sha256": sha256_file(args.selection),
            "selection_episode_count": len(expected),
            "complete_record_count": len(formal_complete),
            "record_file_count": len(formal_files),
            "video_count": len(videos),
            "videos_without_complete_record": [
                str(path.relative_to(args.formal_root))
                for path in videos_without_complete_record
            ],
            "missing_selection_indices": missing_indices,
            "first_missing_selection_index": first_missing_index,
            "first_missing_episode": first_missing,
            "duplicate_complete_identities": duplicate_ids,
            "unexpected_complete_identities": unexpected_ids,
            "gates": formal_gates,
            "observed_worker_error": (
                worker_error_match.group(0) if worker_error_match else None
            ),
            "performance_interpretation_allowed": False,
            "reason_performance_interpretation_forbidden": (
                "The preregistered 66-episode panel is incomplete; missing rows are not "
                "missing at random and cannot be replaced or ignored."
            ),
        },
        "isolated_reproduction": {
            "status": "passed" if all(diagnostic_gates.values()) else "failed",
            "root": str(args.diagnostic_root.resolve()),
            "scope": "runtime_diagnostic_only_not_navigation_performance",
            "arms": diagnostic_arms,
            "gates": diagnostic_gates,
        },
        "causal_interpretation": {
            "excluded": [
                "deterministic invalidity of the frozen HM3D episode identity",
                "deterministic inability of every_observation to produce an accepted initial cache on this identity",
                "a persistent broken ZPlusM/PTv3 signal path in the isolated diagnostic",
            ],
            "not_yet_distinguished": [
                "long-lived process or CUDA/provider-state accumulation",
                "transient resource pressure or allocation fragmentation during the formal run",
                "a nondeterministic reconstruction-quality outlier",
            ],
            "required_next_step": (
                "Repeat the unchanged 66-episode E2 protocol in a clean GPU window; do not "
                "reuse the 48 partial records as efficacy evidence."
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "formal_status": formal_status,
                "formal_complete": len(formal_complete),
                "formal_expected": len(expected),
                "diagnostic_status": payload["isolated_reproduction"]["status"],
                "first_missing_index": first_missing_index,
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
