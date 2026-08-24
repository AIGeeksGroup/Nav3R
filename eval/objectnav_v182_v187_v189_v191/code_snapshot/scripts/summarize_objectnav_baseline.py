#!/usr/bin/env python3
"""Aggregate a complete frozen-selection MTU3D ObjectNav baseline."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
from typing import Any

import numpy as np


METRICS = (
    "success",
    "spl",
    "soft_spl",
    "initial_dtg_m",
    "final_dtg_m",
    "path_length_m",
    "steps",
    "collision_per_action_rate",
    "collision_per_forward_rate",
    "runtime_seconds",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--record", type=Path, action="append", required=True)
    parser.add_argument("--indices", default="")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def read_jsonl(paths: list[Path]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in paths:
        rows.extend(
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        )
    return rows


def mean_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result = {
        metric: float(np.mean([float(row[metric]) for row in rows]))
        for metric in METRICS
    }
    result.update(
        episode_count=len(rows),
        success_count=int(sum(float(row["success"]) for row in rows)),
        stop_count=int(sum(bool(row["stop_called"]) for row in rows)),
        false_stop_count=int(
            sum(bool(row["stop_called"]) and not bool(row["success"]) for row in rows)
        ),
        collision_count=int(sum(int(row["collisions"]) for row in rows)),
        forward_action_count=int(sum(int(row["forward_actions"]) for row in rows)),
    )
    result["dtg_reduction_m"] = (
        result["initial_dtg_m"] - result["final_dtg_m"]
    )
    return result


def bootstrap_mean(values: list[float], *, seed: int) -> list[float]:
    array = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(array), size=(10_000, len(array)))
    means = array[indices].mean(axis=1)
    return [float(value) for value in np.percentile(means, [2.5, 97.5])]


def main() -> None:
    args = parse_args()
    selection = json.loads(args.selection.read_text(encoding="utf-8"))
    all_episodes = selection["episodes"]
    indices = (
        [int(value) for value in args.indices.split(",") if value.strip()]
        if args.indices
        else list(range(len(all_episodes)))
    )
    if len(indices) != len(set(indices)) or not all(
        0 <= index < len(all_episodes) for index in indices
    ):
        raise RuntimeError("invalid or duplicate summary indices")
    ordered_ids = [
        all_episodes[index]["identity_sha256"] for index in indices
    ]
    rows = read_jsonl(args.record)
    indexed = {row["identity_sha256"]: row for row in rows}
    if len(indexed) != len(rows):
        raise RuntimeError("duplicate baseline record identities")
    if set(indexed) != set(ordered_ids):
        raise RuntimeError(
            f"baseline selection mismatch: {len(indexed)}/{len(ordered_ids)}"
        )
    ordered = [indexed[identity] for identity in ordered_ids]
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ordered:
        by_category[row["object_category"]].append(row)
    payload = {
        "schema": "nav3r-mtu3d-objectnav-baseline-summary/v2-subset",
        "selection_sha256": selection["selection_sha256"],
        "selection_indices": indices,
        "aggregate": mean_summary(ordered),
        "bootstrap_95_percent_ci": {
            metric: bootstrap_mean(
                [float(row[metric]) for row in ordered],
                seed=20260815 + offset,
            )
            for offset, metric in enumerate(
                ("success", "spl", "soft_spl", "final_dtg_m")
            )
        },
        "by_category": {
            category: mean_summary(category_rows)
            for category, category_rows in sorted(by_category.items())
        },
        "episodes": [
            {
                key: row[key]
                for key in (
                    "identity_sha256",
                    "scene_id",
                    "episode_id",
                    "object_category",
                    "success",
                    "spl",
                    "soft_spl",
                    "initial_dtg_m",
                    "final_dtg_m",
                    "path_length_m",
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
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
