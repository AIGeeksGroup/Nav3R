#!/usr/bin/env python3
"""Fail-closed audit of minimal/preprocessed R2R episodes and official nDTW GT."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

import numpy as np


def load_gzip(path: Path) -> Mapping[str, Any]:
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        payload = json.load(stream)
    if not isinstance(payload, Mapping):
        raise TypeError(f"expected JSON object in {path}")
    return payload


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def instruction_text(episode: Mapping[str, Any]) -> str:
    instruction = episode.get("instruction")
    if isinstance(instruction, Mapping):
        return str(instruction.get("instruction_text", "")).strip()
    return str(instruction or "").strip()


def vector_error(left: Any, right: Any) -> float:
    a = np.asarray(left, dtype=np.float64)
    b = np.asarray(right, dtype=np.float64)
    if a.shape != b.shape:
        return float("inf")
    return float(np.max(np.abs(a - b))) if a.size else 0.0


def endpoint(episode: Mapping[str, Any]) -> list[float]:
    goals = episode.get("goals") or []
    if len(goals) != 1 or "position" not in goals[0]:
        raise RuntimeError(
            f"episode {episode.get('episode_id')} does not have one point goal"
        )
    return [float(value) for value in goals[0]["position"]]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--minimal", type=Path, required=True)
    parser.add_argument("--preprocessed", type=Path, required=True)
    parser.add_argument("--gt", type=Path, required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    minimal_payload = load_gzip(args.minimal)
    preprocessed_payload = load_gzip(args.preprocessed)
    gt_payload = load_gzip(args.gt)
    selection_payload = json.loads(args.selection.read_text(encoding="utf-8"))
    minimal = {
        str(row["episode_id"]): row for row in minimal_payload.get("episodes", [])
    }
    preprocessed = {
        str(row["episode_id"]): row
        for row in preprocessed_payload.get("episodes", [])
    }
    selected = [str(row["episode_id"]) for row in selection_payload["episodes"]]
    if len(selected) != len(set(selected)):
        raise RuntimeError("selection contains duplicate episode ids")

    shared = sorted(set(minimal) & set(preprocessed))
    mismatches: dict[str, int] = {
        "scene_id": 0,
        "instruction": 0,
        "reference_path": 0,
        "start_position": 0,
        "start_rotation": 0,
        "goal_position": 0,
    }
    maxima = {
        "start_position_max_abs": 0.0,
        "start_rotation_max_abs": 0.0,
        "goal_position_max_abs": 0.0,
    }
    for episode_id in shared:
        left, right = minimal[episode_id], preprocessed[episode_id]
        mismatches["scene_id"] += int(left.get("scene_id") != right.get("scene_id"))
        mismatches["instruction"] += int(
            instruction_text(left) != instruction_text(right)
        )
        mismatches["reference_path"] += int(
            left.get("reference_path") != right.get("reference_path")
        )
        for key, metric in (
            ("start_position", "start_position_max_abs"),
            ("start_rotation", "start_rotation_max_abs"),
        ):
            error = vector_error(left.get(key), right.get(key))
            maxima[metric] = max(maxima[metric], error)
            mismatches[key] += int(error != 0.0)
        goal_error = vector_error(endpoint(left), endpoint(right))
        maxima["goal_position_max_abs"] = max(
            maxima["goal_position_max_abs"], goal_error
        )
        mismatches["goal_position"] += int(goal_error != 0.0)

    missing_selected_minimal = sorted(set(selected) - set(minimal))
    missing_selected_preprocessed = sorted(set(selected) - set(preprocessed))
    missing_selected_gt = sorted(set(selected) - set(gt_payload))
    gt_lengths: list[int] = []
    gt_start_errors: list[float] = []
    gt_goal_errors: list[float] = []
    nonfinite_gt_count = 0
    for episode_id in selected:
        if episode_id not in gt_payload or episode_id not in minimal:
            continue
        locations = np.asarray(
            gt_payload[episode_id].get("locations", []), dtype=np.float64
        ).reshape(-1, 3)
        gt_lengths.append(int(len(locations)))
        if not len(locations) or not np.isfinite(locations).all():
            nonfinite_gt_count += 1
            continue
        gt_start_errors.append(
            float(
                np.linalg.norm(
                    locations[0]
                    - np.asarray(minimal[episode_id]["start_position"], dtype=np.float64)
                )
            )
        )
        gt_goal_errors.append(
            float(
                np.linalg.norm(
                    locations[-1]
                    - np.asarray(endpoint(minimal[episode_id]), dtype=np.float64)
                )
            )
        )

    report = {
        "schema": "nav3r-vlnce-official-data-audit/v1",
        "status": "pass",
        "minimal_sha256": sha256_file(args.minimal),
        "preprocessed_sha256": sha256_file(args.preprocessed),
        "gt_sha256": sha256_file(args.gt),
        "selection_sha256": selection_payload.get("selection_sha256"),
        "minimal_episode_count": len(minimal),
        "preprocessed_episode_count": len(preprocessed),
        "gt_episode_count": len(gt_payload),
        "shared_episode_count": len(shared),
        "minimal_only_episode_count": len(set(minimal) - set(preprocessed)),
        "preprocessed_only_episode_count": len(set(preprocessed) - set(minimal)),
        "episode_field_mismatch_counts": mismatches,
        "episode_numeric_max_abs_errors": maxima,
        "selected_episode_count": len(selected),
        "missing_selected_minimal": missing_selected_minimal,
        "missing_selected_preprocessed": missing_selected_preprocessed,
        "missing_selected_gt": missing_selected_gt,
        "selected_gt_nonfinite_or_empty_count": nonfinite_gt_count,
        "selected_gt_point_count": {
            "minimum": min(gt_lengths) if gt_lengths else None,
            "maximum": max(gt_lengths) if gt_lengths else None,
            "mean": float(np.mean(gt_lengths)) if gt_lengths else None,
        },
        "selected_gt_start_error_m": {
            "maximum": max(gt_start_errors) if gt_start_errors else None,
            "mean": float(np.mean(gt_start_errors)) if gt_start_errors else None,
        },
        "selected_gt_endpoint_to_goal_m": {
            "maximum": max(gt_goal_errors) if gt_goal_errors else None,
            "mean": float(np.mean(gt_goal_errors)) if gt_goal_errors else None,
        },
        "reference_path_used_for_ndtw": False,
        "official_dense_gt_used_for_ndtw": True,
    }
    fatal = (
        any(mismatches.values())
        or any(not math.isfinite(value) for value in maxima.values())
        or bool(missing_selected_minimal)
        or bool(missing_selected_preprocessed)
        or bool(missing_selected_gt)
        or nonfinite_gt_count
    )
    if fatal:
        report["status"] = "fail"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if fatal:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
