#!/usr/bin/env python3
"""Summarize ObjectNav at the preregistered 0.10 m and 0.25 m thresholds."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


METRICS = (
    "success_010m",
    "spl_010m",
    "success_025m",
    "spl_025m",
    "soft_spl",
    "initial_dtg_m",
    "final_dtg_m",
    "path_length_m",
    "steps",
    "collision_per_action_rate",
    "collision_per_forward_rate",
    "runtime_seconds",
)


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {
        metric: float(np.mean([float(row[metric]) for row in rows]))
        for metric in METRICS
    }
    result.update(
        episode_count=len(rows),
        success_010m_count=int(sum(bool(row["success_010m"]) for row in rows)),
        success_025m_count=int(sum(bool(row["success_025m"]) for row in rows)),
        stop_count=int(sum(bool(row["stop_called"]) for row in rows)),
        collision_count=int(sum(int(row["collisions"]) for row in rows)),
    )
    result["dtg_reduction_m"] = result["initial_dtg_m"] - result["final_dtg_m"]
    return result


def scene_bootstrap(
    rows: list[dict[str, Any]], metric: str, *, seed: int
) -> list[float]:
    by_scene: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        by_scene[str(row["scene_id"])].append(float(row[metric]))
    scene_values = [float(np.mean(values)) for values in by_scene.values()]
    array = np.asarray(scene_values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    sampled = rng.integers(0, len(array), size=(10_000, len(array)))
    return [float(value) for value in np.percentile(array[sampled].mean(1), [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--indices", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    indices = [int(value) for value in args.indices.split(",") if value]
    if len(indices) != len(set(indices)):
        raise RuntimeError("duplicate selection index")
    expected = [selection["episodes"][index]["identity_sha256"] for index in indices]
    rows = read_jsonl(args.record)
    by_identity = {str(row["identity_sha256"]): row for row in rows}
    if len(by_identity) != len(rows) or set(by_identity) != set(expected):
        raise RuntimeError("record identities do not exactly match selection")
    ordered = [by_identity[identity] for identity in expected]
    thresholds = {
        "success_010m": (
            "project strict diagnostic: STOP and final geodesic DTG <= 0.10 m"
        ),
        "success_025m": (
            "MTU3D-aligned diagnostic: STOP and final geodesic DTG <= 0.25 m"
        ),
    }
    report = {
        "schema": "nav3r-objectnav-dual-threshold-summary/v75",
        "selection_sha256": selection["selection_sha256"],
        "selection_indices": indices,
        "threshold_definitions": thresholds,
        "aggregate": summarize(ordered),
        "scene_cluster_bootstrap_ci95": {
            metric: scene_bootstrap(ordered, metric, seed=2026081700 + offset)
            for offset, metric in enumerate(
                ("success_010m", "spl_010m", "success_025m", "spl_025m", "soft_spl", "final_dtg_m")
            )
        },
        "by_category": {
            category: summarize(
                [row for row in ordered if str(row["object_category"]) == category]
            )
            for category in sorted({str(row["object_category"]) for row in ordered})
        },
        "episodes": [
            {
                key: row[key]
                for key in (
                    "identity_sha256",
                    "scene_id",
                    "episode_id",
                    "object_category",
                    "success_010m",
                    "spl_010m",
                    "success_025m",
                    "spl_025m",
                    "soft_spl",
                    "initial_dtg_m",
                    "final_dtg_m",
                    "stop_called",
                    "steps",
                    "collisions",
                    "video",
                )
            }
            for row in ordered
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "pass", "output": str(args.output)}))


if __name__ == "__main__":
    main()
