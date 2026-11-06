#!/usr/bin/env python3
"""Audit and summarize the preregistered E3 paired worker-memory profile."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable


ADAPTER_SHA256 = "39650eb345273cb70ae827b91219573d3696d617a6480ea29b5afff3308b437b"
TASK_SHA256 = "ff3964eac22a0ccc0f845512f50c9f5eb2697968876ba7498f4313879ac3fe45"
PROFILE_SCHEMA = "nav3r-e3-worker-memory-profile/v1"
PROFILE_FIELDS = (
    "cuda_current_allocated_mib",
    "cuda_current_reserved_mib",
    "cuda_peak_allocated_mib",
    "cuda_peak_reserved_mib",
    "process_rss_mib",
    "process_peak_rss_mib",
)


def parse_indices(spec: str, episode_count: int) -> list[int]:
    indices: list[int] = []
    for token in spec.split(","):
        token = token.strip()
        if not token:
            continue
        if "-" in token:
            start_text, end_text = token.split("-", 1)
            start, end = int(start_text), int(end_text)
            if end < start:
                raise ValueError(f"descending index range: {token}")
            indices.extend(range(start, end + 1))
        else:
            indices.append(int(token))
    if not indices or len(indices) != len(set(indices)):
        raise ValueError(f"indices must be non-empty and unique: {spec!r}")
    if min(indices) < 0 or max(indices) >= episode_count:
        raise ValueError(
            f"indices {indices} are outside frozen selection of size {episode_count}"
        )
    return indices


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_records(root: Path) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for path in sorted(root.rglob("records_*.jsonl")):
        with path.open("r", encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                identity = str(row["identity_sha256"])
                if identity in records:
                    raise RuntimeError(f"duplicate identity {identity} at {path}:{line_number}")
                row["_record_path"] = str(path)
                records[identity] = row
    return records


def percentile(values: Iterable[float], q: float) -> float | None:
    ordered = sorted(float(value) for value in values if math.isfinite(float(value)))
    if not ordered:
        return None
    position = (len(ordered) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def describe(values: Iterable[float]) -> dict[str, float | int | None]:
    clean = [float(value) for value in values if math.isfinite(float(value))]
    return {
        "count": len(clean),
        "p50": percentile(clean, 0.50),
        "p95": percentile(clean, 0.95),
        "maximum": max(clean) if clean else None,
        "minimum": min(clean) if clean else None,
    }


def memory_profiles(row: dict[str, Any]) -> list[dict[str, Any]]:
    profiles: list[dict[str, Any]] = []
    for decision in row.get("decision_trace") or []:
        profile = (decision.get("details") or {}).get("runtime_memory_profile_e3")
        if profile is not None:
            profiles.append(profile)
    for action in row.get("action_trace") or []:
        scan = action.get("scan_update") or action.get("navigation_point_update")
        if isinstance(scan, dict):
            profile = scan.get("runtime_memory_profile_e3")
            if profile is not None:
                profiles.append(profile)
    return profiles


def zplusm_runtimes(row: dict[str, Any]) -> list[dict[str, Any]]:
    runtimes: list[dict[str, Any]] = []
    for decision in row.get("decision_trace") or []:
        runtime = decision.get("zplusm_runtime")
        if isinstance(runtime, dict):
            runtimes.append(runtime)
    for action in row.get("action_trace") or []:
        for key in ("scan_update", "navigation_point_update"):
            update = action.get(key)
            runtime = update.get("zplusm_runtime") if isinstance(update, dict) else None
            if isinstance(runtime, dict):
                runtimes.append(runtime)
    return runtimes


def episode_summary(row: dict[str, Any]) -> dict[str, Any]:
    profiles = memory_profiles(row)
    if not profiles:
        raise RuntimeError(f"missing memory profile for {row['identity_sha256']}")
    invalid = [
        field
        for profile in profiles
        for field in PROFILE_FIELDS
        if profile.get(field) is None or not math.isfinite(float(profile[field]))
    ]
    if invalid:
        raise RuntimeError(f"invalid memory fields for {row['identity_sha256']}: {invalid}")
    if any(profile.get("schema") != PROFILE_SCHEMA for profile in profiles):
        raise RuntimeError(f"memory schema drift for {row['identity_sha256']}")
    runtimes = zplusm_runtimes(row)
    point_fields = (
        "cumulative_points",
        "window_points",
        "ptv3_trusted_points_before_voxelization",
        "ptv3_trusted_voxels",
    )
    result: dict[str, Any] = {
        "identity_sha256": row["identity_sha256"],
        "scene_id": row["scene_id"],
        "object_category": row["object_category"],
        "steps": int(row["steps"]),
        "runtime_seconds": float(row["runtime_seconds"]),
        "decision_count": len(row.get("decision_trace") or []),
        "profile_sample_count": len(profiles),
        "worker_seconds_p50": percentile(
            [decision["worker_seconds"] for decision in row.get("decision_trace") or []],
            0.50,
        ),
        "worker_seconds_p95": percentile(
            [decision["worker_seconds"] for decision in row.get("decision_trace") or []],
            0.95,
        ),
        "roundtrip_seconds_p50": percentile(
            [decision["roundtrip_seconds"] for decision in row.get("decision_trace") or []],
            0.50,
        ),
        "roundtrip_seconds_p95": percentile(
            [decision["roundtrip_seconds"] for decision in row.get("decision_trace") or []],
            0.95,
        ),
    }
    for field in PROFILE_FIELDS:
        result[field] = max(float(profile[field]) for profile in profiles)
    for field in point_fields:
        values = [float(runtime[field]) for runtime in runtimes if runtime.get(field) is not None]
        result[f"maximum_{field}"] = max(values) if values else 0.0
    return result


def action_signature(row: dict[str, Any]) -> list[str]:
    return [str(action.get("action")) for action in row.get("action_trace") or []]


def arm_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    fields = (*PROFILE_FIELDS, "runtime_seconds", "worker_seconds_p50", "worker_seconds_p95", "roundtrip_seconds_p50", "roundtrip_seconds_p95", "maximum_cumulative_points", "maximum_ptv3_trusted_points_before_voxelization", "maximum_ptv3_trusted_voxels")
    return {field: describe(row[field] for row in rows) for field in fields}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--correct-root", type=Path, required=True)
    parser.add_argument("--archived-baseline-root", type=Path, required=True)
    parser.add_argument("--archived-correct-root", type=Path, required=True)
    parser.add_argument("--instrumented-worker", type=Path, required=True)
    parser.add_argument("--scope", choices=("smoke", "formal"), required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    all_episodes = selection["episodes"]
    selected_indices = parse_indices(args.indices, len(all_episodes))
    identities = [str(all_episodes[index]["identity_sha256"]) for index in selected_indices]
    expected = set(identities)
    expected_count = 1 if args.scope == "smoke" else 12
    baseline = load_records(args.baseline_root)
    correct = load_records(args.correct_root)
    archived_baseline_all = load_records(args.archived_baseline_root)
    archived_correct_all = load_records(args.archived_correct_root)
    archived_baseline = {identity: archived_baseline_all[identity] for identity in identities}
    archived_correct = {identity: archived_correct_all[identity] for identity in identities}
    if set(baseline) != expected or set(correct) != expected:
        raise RuntimeError("profile identity sets do not equal the frozen selection")

    episode_rows = {
        "baseline": [episode_summary(baseline[identity]) for identity in identities],
        "correct": [episode_summary(correct[identity]) for identity in identities],
    }
    behavior_exact = {
        "baseline": all(
            action_signature(baseline[identity]) == action_signature(archived_baseline[identity])
            and abs(float(baseline[identity]["final_dtg_m"]) - float(archived_baseline[identity]["final_dtg_m"])) <= 1e-5
            for identity in identities
        ),
        "correct": all(
            action_signature(correct[identity]) == action_signature(archived_correct[identity])
            and abs(float(correct[identity]["final_dtg_m"]) - float(archived_correct[identity]["final_dtg_m"])) <= 1e-5
            for identity in identities
        ),
    }
    gates = {
        "identity_sets_exact": set(baseline) == set(correct) == expected,
        "selected_identity_count_exact": len(expected) == expected_count,
        "selected_indices_exact_for_scope": (
            selected_indices == [0]
            if args.scope == "smoke"
            else selected_indices == list(range(12))
        ),
        "memory_profiles_complete": all(
            row["profile_sample_count"] > 0
            for arm_rows in episode_rows.values()
            for row in arm_rows
        ),
        "instrumented_worker_sha_exact": sha256_file(args.instrumented_worker)
        == "cc8594dbc11b87da030090dceb96fadd0794b9ed4e84436624e164a9bfbe43d7",
        "baseline_behavior_exact_archived": behavior_exact["baseline"],
        "correct_behavior_exact_archived": behavior_exact["correct"],
        "correct_adapter_exact": all(
            row.get("point_adapter_checkpoint_sha256") == ADAPTER_SHA256
            for row in correct.values()
        ),
        "task_adapter_exact_both_arms": all(
            row.get("shared_task_adapter_checkpoint_sha256") == TASK_SHA256
            for arm in (baseline, correct)
            for row in arm.values()
        ),
    }
    by_arm_identity = {
        arm: {row["identity_sha256"]: row for row in rows}
        for arm, rows in episode_rows.items()
    }
    paired = []
    for identity in identities:
        base = by_arm_identity["baseline"][identity]
        point = by_arm_identity["correct"][identity]
        paired.append(
            {
                "identity_sha256": identity,
                "scene_id": point["scene_id"],
                "object_category": point["object_category"],
                **{
                    f"delta_{field}": point[field] - base[field]
                    for field in PROFILE_FIELDS
                },
            }
        )
    output = {
        "schema": "nav3r-icra2027-v011-e3-memory-profile-analysis/v1",
        "status": "passed" if all(gates.values()) else "failed",
        "gates": gates,
        "selection": {
            "path": str(args.selection),
            "file_sha256": sha256_file(args.selection),
            "internal_sha256": selection["selection_sha256"],
            "episode_count": len(identities),
            "scope": args.scope,
            "indices": selected_indices,
        },
        "telemetry_scope": "persistent MTU3D/Nav3R worker only",
        "summaries": {arm: arm_summary(rows) for arm, rows in episode_rows.items()},
        "paired_differences": {
            field: describe(row[f"delta_{field}"] for row in paired)
            for field in PROFILE_FIELDS
        },
        "behavior_exact": behavior_exact,
        "episodes": episode_rows,
        "paired_rows": paired,
        "interpretation_boundary": "H100 worker overhead only; no real-time or consumer-GPU claim",
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_rows = []
    for arm, rows in episode_rows.items():
        csv_rows.extend({"arm": arm, **row} for row in rows)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
        writer.writeheader()
        writer.writerows(csv_rows)
    print(json.dumps({"status": output["status"], "gates": gates, "summaries": output["summaries"]}))


if __name__ == "__main__":
    main()
