#!/usr/bin/env python3
"""Summarize accepted/rejected/skipped online ZPlusM updates from records."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import Iterable

import numpy as np


def runtimes(record: dict) -> list[dict]:
    result = []
    actions = record["action_trace"]
    for action_index, action in enumerate(actions):
        update = (
            action.get("scan_update")
            if action.get("phase") == "initial_scan"
            else action.get("navigation_point_update")
        )
        runtime = (update or {}).get("zplusm_runtime") or {}
        if "zplusm_update_accepted" in runtime:
            previous = actions[action_index - 1] if action_index > 0 else {}
            result.append(
                {
                    **runtime,
                    "_phase": str(action.get("phase", "unknown")),
                    "_action": str(action.get("action", "unknown")),
                    # The update consumes the observation captured before the
                    # action stored on this trace row.  Attribute sensor motion
                    # to the preceding action instead of the future action.
                    "_observation_preceding_action": str(
                        previous.get("action", "episode_start")
                    ),
                    "_observation_preceding_displacement_m": float(
                        previous.get("displacement_m", 0.0)
                    ),
                    "_step": int(action.get("step", -1)),
                }
            )
    return result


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


def grouped_acceptance(rows: list[dict], key: str) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(str(row.get(key, "missing")), []).append(row)
    return {
        name: {
            "accepted": sum(bool(row["zplusm_update_accepted"]) for row in values),
            "rejected": sum(not bool(row["zplusm_update_accepted"]) for row in values),
            "attempted": len(values),
            "acceptance_rate": (
                sum(bool(row["zplusm_update_accepted"]) for row in values)
                / max(len(values), 1)
            ),
        }
        for name, values in sorted(groups.items())
    }


def reconstruction_motion_bin(row: dict) -> str:
    translation = float(row.get("reconstruction_input_translation_m", 0.0))
    rotation = float(row.get("reconstruction_input_rotation_deg", 0.0))
    if translation >= 0.05:
        return "translated_ge_0.05m"
    if rotation < 1.0:
        return "near_static"
    if rotation <= 30.5:
        return "rotation_le_30deg"
    if rotation <= 60.5:
        return "rotation_30_to_60deg"
    return "rotation_gt_60deg"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    episodes = []
    all_valid = []
    paths = record_paths(args.record)
    for path in paths:
        with path.open("r", encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                record = json.loads(line)
                updates = runtimes(record)
                valid = [
                    item
                    for item in updates
                    if item["zplusm_update_accepted"] is not None
                ]
                accepted = [
                    item for item in valid if item["zplusm_update_accepted"]
                ]
                all_valid.extend(valid)
                episodes.append(
                    {
                        "episode_id": str(record["episode_id"]),
                        "scene_id": str(record["scene_id"]),
                        "accepted": len(accepted),
                        "valid_update_attempts": len(valid),
                        "acceptance_rate": len(accepted) / max(len(valid), 1),
                        "skipped": sum(
                            item["zplusm_update_accepted"] is None
                            for item in updates
                        ),
                        "rejected": len(valid) - len(accepted),
                        "decision_count": int(record["decision_count"]),
                        "final_dtg_m": float(record["final_dtg_m"]),
                        "success_010m": float(record["success_010m"]),
                        "success_025m": float(record["success_025m"]),
                    }
                )
    accepted = [item for item in all_valid if item["zplusm_update_accepted"]]
    rejected = [item for item in all_valid if not item["zplusm_update_accepted"]]
    for item in all_valid:
        item["_reconstruction_motion_bin"] = reconstruction_motion_bin(item)
    rejection_gate_counts = Counter()
    for item in rejected:
        reason = str(item.get("zplusm_update_rejected_reason", "unknown"))
        if reason.startswith("ValueError: zplusm RGB-D metric residual gate failed"):
            reason = "metric_residual_gate"
        elif "trusted voxels remain" in reason:
            reason = "insufficient_trusted_voxels"
        elif "scale matches" in reason or "metric-scale ratios" in reason:
            reason = "insufficient_scale_matches"
        rejection_gate_counts[reason] += 1
    rejected_with_metrics = [
        item
        for item in rejected
        if "metric_depth_error_median_m" in item
        and "metric_depth_error_p90_m" in item
    ]
    rejected_median_only = sum(
        float(item["metric_depth_error_median_m"])
        > float(item["metric_depth_error_gate_m"]["median"])
        and float(item["metric_depth_error_p90_m"])
        <= float(item["metric_depth_error_gate_m"]["p90"])
        for item in rejected_with_metrics
    )
    rejected_p90_only = sum(
        float(item["metric_depth_error_median_m"])
        <= float(item["metric_depth_error_gate_m"]["median"])
        and float(item["metric_depth_error_p90_m"])
        > float(item["metric_depth_error_gate_m"]["p90"])
        for item in rejected_with_metrics
    )
    rejected_both = sum(
        float(item["metric_depth_error_median_m"])
        > float(item["metric_depth_error_gate_m"]["median"])
        and float(item["metric_depth_error_p90_m"])
        > float(item["metric_depth_error_gate_m"]["p90"])
        for item in rejected_with_metrics
    )
    report = {
        "schema": "nav3r-zplusm-runtime-summary/v26",
        "episodes": episodes,
        "combined": {
            "accepted": len(accepted),
            "valid_update_attempts": len(all_valid),
            "acceptance_rate": len(accepted) / max(len(all_valid), 1),
            "metric_depth_error_median_median_m": float(
                np.median(
                    [item["metric_depth_error_median_m"] for item in accepted]
                )
            ),
            "metric_depth_error_p90_median_m": float(
                np.median([item["metric_depth_error_p90_m"] for item in accepted])
            ),
            "trusted_voxels_median": float(
                np.median([item["ptv3_trusted_voxels"] for item in accepted])
            ),
            "trusted_voxels_min": int(
                min(item["ptv3_trusted_voxels"] for item in accepted)
            ),
            "rejection_reason_counts": dict(rejection_gate_counts),
            "acceptance_by_phase": grouped_acceptance(all_valid, "_phase"),
            "acceptance_by_action": grouped_acceptance(all_valid, "_action"),
            "acceptance_by_observation_preceding_action": grouped_acceptance(
                all_valid, "_observation_preceding_action"
            ),
            "acceptance_by_reconstruction_input_source": grouped_acceptance(
                all_valid, "reconstruction_input_source"
            ),
            "acceptance_by_reconstruction_motion": grouped_acceptance(
                all_valid, "_reconstruction_motion_bin"
            ),
            "rejections_by_phase": dict(
                Counter(item["_phase"] for item in rejected)
            ),
            "rejections_by_action": dict(
                Counter(item["_action"] for item in rejected)
            ),
            "rejections_by_observation_preceding_action": dict(
                Counter(item["_observation_preceding_action"] for item in rejected)
            ),
            "metric_gate_failure_breakdown": {
                "median_only": rejected_median_only,
                "p90_only": rejected_p90_only,
                "both": rejected_both,
            },
            "rejected_metric_depth_error_median_median_m": (
                float(
                    np.median(
                        [
                            item["metric_depth_error_median_m"]
                            for item in rejected_with_metrics
                        ]
                    )
                )
                if rejected_with_metrics
                else None
            ),
            "rejected_metric_depth_error_p90_median_m": (
                float(
                    np.median(
                        [item["metric_depth_error_p90_m"] for item in rejected_with_metrics]
                    )
                )
                if rejected_with_metrics
                else None
            ),
        },
    }
    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
