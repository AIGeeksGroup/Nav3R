#!/usr/bin/env python3
"""Summarize online cumulative ZPlusM/PTv3 quality from navigation records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any, Iterable


MINIMUM_ACCEPTED_UPDATE_RATE = 0.90


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def record_paths(requested: Iterable[Path]) -> list[Path]:
    output: list[Path] = []
    for path in requested:
        if path.is_file():
            output.append(path)
        elif path.is_dir():
            output.extend(sorted(path.rglob("records_*.jsonl")))
        else:
            raise FileNotFoundError(path)
    unique = list(dict.fromkeys(path.resolve() for path in output))
    if not unique:
        raise FileNotFoundError("no records_*.jsonl files found")
    return unique


def finite_values(rows: list[dict[str, Any]], key: str) -> list[float]:
    values = []
    for row in rows:
        value = row.get(key)
        if value is not None and math.isfinite(float(value)):
            values.append(float(value))
    return values


def summary(values: list[float]) -> dict[str, float | int | None]:
    if not values:
        return {"count": 0, "mean": None, "median": None, "minimum": None, "maximum": None}
    return {
        "count": len(values),
        "mean": mean(values),
        "median": median(values),
        "minimum": min(values),
        "maximum": max(values),
    }


def reconstruction_quality_gates(
    *,
    episode_rows: list[dict[str, Any]],
    trusted: list[float],
    median_error: list[float],
    p90_error: list[float],
    accepted_count: int,
    rejected_count: int,
) -> tuple[float, dict[str, bool]]:
    rate = accepted_count / max(accepted_count + rejected_count, 1)
    return rate, {
        "accepted_update_rate_ge_0_90": rate >= MINIMUM_ACCEPTED_UPDATE_RATE,
        "every_episode_has_accepted_update": all(
            row["accepted_update_count"] > 0 for row in episode_rows
        ),
        "every_accepted_map_has_at_least_128_trusted_voxels": bool(trusted)
        and min(trusted) >= 128,
        "every_accepted_update_median_depth_residual_le_0_10m": bool(median_error)
        and max(median_error) <= 0.10,
        "every_accepted_update_p90_depth_residual_le_0_20m": bool(p90_error)
        and max(p90_error) <= 0.20,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--policy")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    paths = record_paths(args.record)
    records: dict[str, dict[str, Any]] = {}
    for path in paths:
        for line_number, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if not line.strip():
                continue
            record = json.loads(line)
            if args.policy and record.get("policy") != args.policy:
                continue
            if record.get("status") != "complete":
                raise ValueError(f"incomplete record at {path}:{line_number}")
            identity = str(record.get("identity_sha256", ""))
            if len(identity) != 64:
                raise ValueError(f"invalid identity at {path}:{line_number}")
            if identity in records and records[identity] != record:
                raise ValueError(f"conflicting duplicate record {identity}")
            records[identity] = record
    if not records:
        raise ValueError("no matching complete records")

    accepted: list[dict[str, Any]] = []
    rejected_count = 0
    skipped_count = 0
    episode_rows = []
    for identity, record in records.items():
        episode_updates: list[dict[str, Any]] = []
        for action in record.get("action_trace") or []:
            update = (
                action.get("scan_update")
                if action.get("phase") == "initial_scan"
                else action.get("navigation_point_update")
            )
            if not update:
                continue
            runtime = dict(update.get("zplusm_runtime") or {})
            if runtime.get("zplusm_update_accepted") is True:
                accepted.append(runtime)
                episode_updates.append(runtime)
            elif runtime.get("zplusm_update_accepted") is False:
                rejected_count += 1
            elif runtime.get("zplusm_update_skipped") is True:
                skipped_count += 1
        episode_rows.append(
            {
                "identity_sha256": identity,
                "scene_id": record["scene_id"],
                "episode_id": record["episode_id"],
                "accepted_update_count": len(episode_updates),
                "initial_scan_successful_point_updates": int(
                    record.get("initial_scan_successful_point_updates", 0)
                ),
                "navigation_successful_point_updates": int(
                    record.get("navigation_successful_point_updates", 0)
                ),
                "maximum_cumulative_points": max(
                    (int(row.get("cumulative_points", 0)) for row in episode_updates),
                    default=0,
                ),
                "maximum_trusted_voxels": max(
                    (int(row.get("ptv3_trusted_voxels", 0)) for row in episode_updates),
                    default=0,
                ),
            }
        )

    trusted = finite_values(accepted, "ptv3_trusted_voxels")
    median_error = finite_values(accepted, "metric_depth_error_median_m")
    p90_error = finite_values(accepted, "metric_depth_error_p90_m")
    cumulative_points = finite_values(accepted, "cumulative_points")
    hint_coverage = finite_values(accepted, "sensor_depth_hint_coverage")
    accepted_rate, gates = reconstruction_quality_gates(
        episode_rows=episode_rows,
        trusted=trusted,
        median_error=median_error,
        p90_error=p90_error,
        accepted_count=len(accepted),
        rejected_count=rejected_count,
    )
    output = {
        "schema": "nav3r-online-zplusm-runtime-quality/v30",
        "status": "pass" if all(gates.values()) else "fail",
        "metric_scope": (
            "online RGB-D-conditioned reconstruction consistency and PTv3 input coverage; "
            "not an independent RGB-D ground-truth geometry benchmark"
        ),
        "episode_count": len(records),
        "accepted_update_count": len(accepted),
        "rejected_update_count": rejected_count,
        "skipped_duplicate_or_invalid_update_count": skipped_count,
        "accepted_update_rate_over_attempted_non_skipped": accepted_rate,
        "predeclared_thresholds": {
            "minimum_accepted_update_rate_over_attempted_non_skipped": (
                MINIMUM_ACCEPTED_UPDATE_RATE
            ),
            "minimum_trusted_voxels_per_accepted_map": 128,
            "maximum_median_depth_residual_m": 0.10,
            "maximum_p90_depth_residual_m": 0.20,
        },
        "accepted_metrics": {
            "trusted_voxels": summary(trusted),
            "cumulative_points": summary(cumulative_points),
            "metric_depth_error_median_m": summary(median_error),
            "metric_depth_error_p90_m": summary(p90_error),
            "sensor_depth_hint_coverage": summary(hint_coverage),
        },
        "gates": gates,
        "sources": [
            {"path": str(path), "sha256": sha256_file(path)} for path in paths
        ],
        "episodes": episode_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "status": output["status"],
                "episode_count": output["episode_count"],
                "accepted_update_count": output["accepted_update_count"],
                "accepted_metrics": output["accepted_metrics"],
                "gates": gates,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
